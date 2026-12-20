"""
VideoMAE model creation and classification head replacement.

This module handles:
- Loading a pretrained VideoMAE model from Hugging Face
- Replacing the classification head for binary (real/fake) detection
- Optional backbone freezing for efficient fine-tuning
"""

import torch
import os
import json
import random
import numpy as np
from dataclasses import asdict, is_dataclass
from typing import Any, Optional
from types import SimpleNamespace
from typing import Tuple
from transformers import (
    VideoMAEForVideoClassification,
    VideoMAEImageProcessor,
)

from .config import Config


class TemporalFeatureAggregator(torch.nn.Module):
    """Attend over ordered VideoMAE segment features."""

    def __init__(self, hidden_size: int, num_heads: int, num_layers: int):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError(
                "Temporal attention heads must divide the VideoMAE hidden size."
            )
        if num_layers < 1:
            raise ValueError("Temporal attention requires at least one layer.")
        layer = torch.nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = torch.nn.TransformerEncoder(layer, num_layers=num_layers)
        self.attention = torch.nn.Linear(hidden_size, 1)

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ordered = self.encoder(features)
        scores = self.attention(ordered).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(ordered * weights.unsqueeze(-1), dim=1)
        return pooled, weights


class TemporalVideoMAEClassifier(torch.nn.Module):
    """VideoMAE classifier with trainable ordered temporal feature fusion."""

    def __init__(self, backbone, num_labels: int, config: Config):
        super().__init__()
        self.videomae = backbone.videomae
        self.fc_norm = backbone.fc_norm
        self.temporal_aggregator = TemporalFeatureAggregator(
            backbone.config.hidden_size,
            config.temporal_attention_heads,
            config.temporal_attention_layers,
        )
        if config.temporal_fusion_strategy == "concat":
            classifier_input_size = backbone.config.hidden_size * 2
        else:
            classifier_input_size = backbone.config.hidden_size
        self.classifier = torch.nn.Linear(classifier_input_size, num_labels)
        self.temporal_fusion_strategy = config.temporal_fusion_strategy
        self.config = backbone.config

    def forward(self, pixel_values: torch.Tensor, **kwargs):
        if pixel_values.ndim == 5:
            pixel_values = pixel_values.unsqueeze(1)
        if pixel_values.ndim != 6:
            raise ValueError(
                "TemporalVideoMAEClassifier expects [batch, segments, frames, channels, height, width]."
            )

        batch_size, segments = pixel_values.shape[:2]
        flattened = pixel_values.reshape(-1, *pixel_values.shape[2:])
        outputs = self.videomae(
            pixel_values=flattened,
            output_hidden_states=True,
            return_dict=True,
        )
        # VideoMAE has patch tokens rather than a CLS token. Match the
        # pretrained classifier's mean-token representation for each segment.
        tokens = outputs.last_hidden_state.mean(dim=1)
        segment_features = self.fc_norm(tokens).reshape(
            batch_size, segments, -1
        )
        temporal_features, attention_weights = self.temporal_aggregator(
            segment_features
        )
        spatial_features = segment_features.mean(dim=1)
        if self.temporal_fusion_strategy == "spatial_only":
            fused = spatial_features
        elif self.temporal_fusion_strategy == "temporal_only":
            fused = temporal_features
        else:
            fused = torch.cat([spatial_features, temporal_features], dim=-1)
        logits = self.classifier(fused)
        return SimpleNamespace(
            logits=logits,
            segment_features=segment_features,
            temporal_features=temporal_features,
            temporal_attention=attention_weights,
        )


def create_model(
    config: Config,
) -> Tuple[torch.nn.Module, VideoMAEImageProcessor]:
    print(f"Loading pretrained model: {config.model_name}")
    print(f"  Number of labels: {config.num_labels}")
    print(f"  Freeze backbone: {config.freeze_backbone}")

    # Build label mappings from config class_names
    # class_names = ["real", "fake"] → id2label = {0: "real", 1: "fake"}
    id2label = {i: name for i, name in enumerate(config.class_names)}
    label2id = {name: i for i, name in enumerate(config.class_names)}

    # Load the image processor (handles normalization with ImageNet stats)
    processor = VideoMAEImageProcessor.from_pretrained(config.model_name)

    # Load the model with a new classification head
    # `ignore_mismatched_sizes=True` discards the pretrained head weights
    # and initializes a new head matching `num_labels`
    model = VideoMAEForVideoClassification.from_pretrained(
        config.model_name,
        num_labels=config.num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    if config.temporal_model_enabled:
        model = TemporalVideoMAEClassifier(model, config.num_labels, config)

    # MODIFIED: Extended freeze/unfreeze logic supporting partial fine-tuning
    # Optionally freeze the backbone (encoder) parameters
    # Only the classification head will be trained
    if config.freeze_backbone:
        _freeze_backbone(model)
    elif config.unfreeze_last_n_blocks > 0:  # ADDED: Partial fine-tuning branch
        _freeze_early_blocks(model, config.unfreeze_last_n_blocks)
    # else: full fine-tuning — all params remain trainable  # ADDED

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Frozen parameters: {total_params - trainable_params:,}")
    print(f"  Model number of frames: {model.config.num_frames}")
    print(f"  Temporal model: {config.temporal_model_enabled}")

    return model, processor


def _freeze_backbone(model: torch.nn.Module):
    """
    Freeze all parameters in the VideoMAE encoder.

    Only the classification head (fc_norm + classifier) remains trainable.
    This significantly reduces memory usage and training time.
    """
    # Freeze the ViT encoder
    for param in model.videomae.parameters():
        param.requires_grad = False

    # The classification head remains trainable:
    # model.fc_norm and model.classifier


# ADDED: Partial fine-tuning — freeze early transformer blocks
def _freeze_early_blocks(model: torch.nn.Module, num_unfrozen: int):
    """
    Freeze all encoder blocks except the last `num_unfrozen` transformer blocks.
    Embeddings and early blocks are frozen. Last N blocks + classifier remain trainable.
    """
    # Freeze embeddings
    for param in model.videomae.embeddings.parameters():
        param.requires_grad = False

    # Freeze all encoder layers first
    for param in model.videomae.encoder.parameters():
        param.requires_grad = False

    # Unfreeze last N blocks
    total_layers = len(model.videomae.encoder.layer)
    for i in range(total_layers - num_unfrozen, total_layers):
        for param in model.videomae.encoder.layer[i].parameters():
            param.requires_grad = True

    # layernorm stays trainable
    for param in model.videomae.layernorm.parameters():
        param.requires_grad = True


def unfreeze_backbone(model: VideoMAEForVideoClassification):
    """
    Unfreeze all backbone parameters for full fine-tuning.

    Call this after initial head-only training for gradual unfreezing.
    """
    for param in model.videomae.parameters():
        param.requires_grad = True


# ADDED: Differential learning rate parameter groups
def get_parameter_groups(model: VideoMAEForVideoClassification, config: Config) -> list:
    """
    Build optimizer parameter groups with differential learning rates.

    Returns list of dicts for torch.optim.AdamW:
    - Encoder params → config.encoder_learning_rate
    - Classifier params (fc_norm + classifier) → config.learning_rate

    Only includes parameters with requires_grad=True.
    """
    encoder_params = [
        p for p in model.videomae.parameters() if p.requires_grad
    ]
    classifier_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("videomae.")
    ]

    groups = []
    if encoder_params:
        groups.append({"params": encoder_params, "lr": config.encoder_learning_rate})
    if classifier_params:
        groups.append({"params": classifier_params, "lr": config.learning_rate})

    return groups


def save_checkpoint(
    model: VideoMAEForVideoClassification,
    config: Config,
    epoch: int,
    val_loss: float,
    val_accuracy: float,
):
    """
    Save a training checkpoint with model weights and metadata.

    The checkpoint contains everything needed to reconstruct the model
    and resume training or perform inference.
    """
    import os
    import json

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_name": config.model_name,
        "num_labels": config.num_labels,
        "class_names": config.class_names,
        "num_frames": config.num_frames,
        "image_size": config.image_size,
        "epoch": epoch,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "class_to_idx": {name: index for index, name in enumerate(config.class_names)},
        "preprocessing": _preprocessing_metadata(config),
        "temporal_model_enabled": config.temporal_model_enabled,
        "temporal_segments": config.temporal_segments,
        "temporal_attention_heads": config.temporal_attention_heads,
        "temporal_attention_layers": config.temporal_attention_layers,
        "temporal_fusion_strategy": config.temporal_fusion_strategy,
    }

    torch.save(checkpoint, config.checkpoint_path)
    print(f"  Checkpoint saved: {config.checkpoint_path}")

    # Save class names separately for easy access
    with open(config.class_names_path, "w") as f:
        json.dump(config.class_names, f, indent=2)
    print(f"  Class names saved: {config.class_names_path}")


def _checkpoint_metadata(config: Config, dataset_manifest: Optional[str]) -> dict:
    config_state = asdict(config) if is_dataclass(config) else vars(config).copy()
    return {
        "model_name": config.model_name,
        "num_labels": config.num_labels,
        "class_names": list(config.class_names),
        "class_to_idx": {
            name: index for index, name in enumerate(config.class_names)
        },
        "num_frames": config.num_frames,
        "image_size": config.image_size,
        "training_config": config_state,
        "dataset_manifest": dataset_manifest,
        "preprocessing": _preprocessing_metadata(config),
        "temporal_model_enabled": config.temporal_model_enabled,
        "temporal_segments": config.temporal_segments,
        "temporal_attention_heads": config.temporal_attention_heads,
        "temporal_attention_layers": config.temporal_attention_layers,
        "temporal_fusion_strategy": config.temporal_fusion_strategy,
    }


def _preprocessing_metadata(config: Config) -> dict:
    """Return the preprocessing contract used to train the checkpoint."""
    return {
        "num_frames": config.num_frames,
        "image_size": config.image_size,
        "resize_shorter_side": config.resize_shorter_side,
        "use_face_cropping": config.use_face_cropping,
        "face_expand_ratio": config.face_expand_ratio,
        "rgb": True,
        "processor_model": config.model_name,
        "augmentation": {
            "training_only": True,
            "scale": [
                config.augmentation_scale_min,
                config.augmentation_scale_max,
            ],
            "horizontal_flip_probability": 0.5,
            "brightness": config.augmentation_brightness,
            "contrast": config.augmentation_contrast,
            "saturation": config.augmentation_saturation,
        },
    }


def _rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def save_resume_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    config: Config,
    epoch: int,
    best_val_loss: float,
    best_val_accuracy: float,
    early_stopping_counter: int,
    early_stopping_best_loss: Optional[float],
    dataset_manifest: Optional[str],
) -> str:
    """Save the complete state required to continue training exactly."""
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    checkpoint = {
        **_checkpoint_metadata(config, dataset_manifest),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_accuracy,
        "early_stopping_counter": early_stopping_counter,
        "early_stopping_best_loss": early_stopping_best_loss,
        "rng_state": _rng_state(),
    }
    torch.save(checkpoint, config.resume_checkpoint_path)
    print(f"  Resume checkpoint saved: {config.resume_checkpoint_path}")
    return config.resume_checkpoint_path


def restore_training_state(
    checkpoint: dict,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
) -> None:
    """Restore model, optimizer, scheduler, scaler, and RNG state."""
    required_keys = {"model_state_dict", "optimizer_state_dict", "scheduler_state_dict"}
    missing = required_keys - checkpoint.keys()
    if missing:
        raise ValueError(
            "Checkpoint is not a full resume checkpoint; missing: "
            + ", ".join(sorted(missing))
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    for parameter in model.parameters():
        state = optimizer.state.get(parameter)
        if state:
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(parameter.device)
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    state = checkpoint.get("rng_state")
    if state:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if torch.cuda.is_available() and state.get("cuda") is not None:
            torch.cuda.set_rng_state_all(state["cuda"])


def load_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[VideoMAEForVideoClassification, VideoMAEImageProcessor, dict]:
    """
    Load a saved checkpoint and reconstruct the model.

    Args:
        checkpoint_path: Path to the .pth checkpoint file.
        device: Device to load the model onto.

    Returns:
        Tuple of (model, processor, checkpoint_metadata).
    """
    print(f"Loading checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_name = checkpoint["model_name"]
    num_labels = checkpoint["num_labels"]

    # Reconstruct model architecture
    processor = VideoMAEImageProcessor.from_pretrained(model_name)
    backbone = VideoMAEForVideoClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    )

    if checkpoint.get("temporal_model_enabled", False):
        temporal_config = Config(
            model_name=model_name,
            num_labels=num_labels,
            class_names=checkpoint.get("class_names", ["real", "fake"]),
            num_frames=checkpoint.get("num_frames", 8),
            image_size=checkpoint.get("image_size", 224),
            temporal_model_enabled=True,
            temporal_segments=checkpoint.get("temporal_segments", 4),
            temporal_attention_heads=checkpoint.get("temporal_attention_heads", 8),
            temporal_attention_layers=checkpoint.get("temporal_attention_layers", 1),
            temporal_fusion_strategy=checkpoint.get(
                "temporal_fusion_strategy", "concat"
            ),
        )
        model = TemporalVideoMAEClassifier(backbone, num_labels, temporal_config)
    else:
        model = backbone

    # Load trained weights
    state_dict = checkpoint["model_state_dict"]

    # Load checkpoint while allowing architecture-specific extra parameters
    missing_keys, unexpected_keys = model.load_state_dict(
        state_dict,
        strict=False
    )

    print("\nCheckpoint loading report:")
    print("Missing keys:", missing_keys)
    print("Unexpected keys:", unexpected_keys)

    # Fail if there are unexpected differences beyond the known key.bias issue
    unexpected_other = [
        key for key in unexpected_keys
        if not key.endswith(".attention.attention.key.bias")
    ]

    if unexpected_other:
        raise RuntimeError(
            f"Unexpected checkpoint parameters: {unexpected_other}"
        )

    if missing_keys:
        raise RuntimeError(
            f"Missing model parameters: {missing_keys}"
        )

    print("Checkpoint loaded successfully!")
    model.to(device)
    model.eval()

    print(f"  Model: {model_name}")
    print(f"  Labels: {num_labels}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Val accuracy: {checkpoint.get('val_accuracy', 'N/A')}")

    return model, processor, checkpoint
