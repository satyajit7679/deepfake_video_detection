"""
Configuration for AI-Generated / Fake Video Detection using VideoMAE.

All hyperparameters, paths, and settings are centralized here.
Modify values in this file to customize training and inference behavior.
"""

import os
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional


# ──────────────────────────────────────────────
# Project root (parent of src/)
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ──────────────────────────────────────────────
# FaceForensics++ dataset path
# ──────────────────────────────────────────────
DEFAULT_DATASET_ROOT = Path(
    os.getenv(
        "FACEFORENSICS_DATASET_PATH",
        str(PROJECT_ROOT / "datasets" / "FaceForensics++_C23"),
    )
)

DATASET_ROOT = DEFAULT_DATASET_ROOT


@dataclass
class Config:
    """Central configuration for the entire project."""

    # ──────────────────────────────────────────────
    # Model
    # ──────────────────────────────────────────────
    model_name: str = "MCG-NJU/videomae-base"
    num_labels: int = 2
    class_names: List[str] = field(default_factory=lambda: ["real", "fake"])

    # ──────────────────────────────────────────────
    # Video preprocessing
    # ──────────────────────────────────────────────
    num_frames: int = 8           # Number of frames per clip
    image_size: int = 224         # Spatial resolution expected by the model
    resize_shorter_side: int = 256
    augmentation_scale_min: float = 0.7
    augmentation_scale_max: float = 1.0
    augmentation_brightness: float = 0.1
    augmentation_contrast: float = 0.1
    augmentation_saturation: float = 0.1
    video_extensions: tuple = (".mp4", ".avi", ".mov", ".mkv", ".webm")

    # ──────────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────────
    batch_size: int = 2
    num_workers: int = 0             # 0 = main process only (safer for Colab RAM)
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    epochs: int = 20
    patience: int = 5             # Early stopping patience (≤ epochs)
    seed: int = 42

    # ──────────────────────────────────────────────
    # Memory-efficient training
    # ──────────────────────────────────────────────
    freeze_backbone: bool = False       # MODIFIED: Allow full/partial fine-tuning (was True)
    encoder_learning_rate: float = 1e-5  # ADDED: Lower LR for pretrained encoder
    use_mixed_precision: bool = True    # FP16 on CUDA, disabled on CPU
    gradient_accumulation_steps: int = 1
    gradient_clip_max_norm: float = 1.0  # ADDED: Max gradient norm for clipping
    unfreeze_last_n_blocks: int = 0  # ADDED: 0 = full fine-tune, N>0 = unfreeze last N transformer blocks only

    # ──────────────────────────────────────────────
    # Dataset split ratios
    # ──────────────────────────────────────────────
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10

    # ──────────────────────────────────────────────
    # Video limits (cap the number of videos per split)
    # Set to None to use all available videos.
    # ──────────────────────────────────────────────
    max_train_videos: Optional[int] = 1000
    max_val_videos: Optional[int] = 200

    # ──────────────────────────────────────────────
    # Paths
    # ──────────────────────────────────────────────
    dataset_root: str = str(DATASET_ROOT)
    output_dir: str = str(PROJECT_ROOT / "outputs")
    checkpoint_dir: str = str(PROJECT_ROOT / "outputs" / "checkpoints")
    checkpoint_name: str = "best_model.pt"
    resume_checkpoint_name: str = "latest_resume.pt"
    class_names_file: str = "class_names.json"

    # ──────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────
    num_clips_for_inference: int = 4    # Sample multiple clips per video for aggregation

    # ADDED: Face detection settings
    use_face_cropping: bool = True
    face_expand_ratio: float = 1.3  # Bounding box expansion factor

    # ADDED: Temporal analysis
    enable_temporal_analysis: bool = True
    temporal_model_enabled: bool = True
    temporal_segments: int = 4
    temporal_attention_heads: int = 8
    temporal_attention_layers: int = 1
    temporal_fusion_strategy: str = "concat"
    split_csv_override: Optional[str] = None

    # ADDED: Cross-dataset evaluation paths
    celebdf_root: str = os.getenv("CELEBDF_V2_PATH", "")
    dfdc_root: str = ""
    genvidbench_root: str = ""

    # ADDED: Classification threshold
    classification_threshold: float = 0.5

    def __post_init__(self):
        """Run directory creation and validation on init."""
        self.create_directories()
        self.validate()

    def create_directories(self):
        """Create output directories so downstream code never fails on missing dirs."""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def validate(self):
        """Validate configuration and warn about potential issues."""
        # Warn (don't error) if dataset root is missing — it may be overridden via CLI
        if not os.path.isdir(self.dataset_root):
            import warnings
            warnings.warn(
                f"Dataset root does not exist yet: {self.dataset_root}. "
                f"Set via --dataset_path, FACEFORENSICS_DATASET_PATH env var, "
                f"or edit src/config.py."
            )

        # Validate split ratios sum to 1.0
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.4f} "
                f"(train={self.train_ratio}, val={self.val_ratio}, test={self.test_ratio})"
            )

        # Info: VideoMAE default is 16 frames, but other counts (e.g. 8) are supported
        if self.num_frames not in (8, 16):
            import warnings
            warnings.warn(
                f"num_frames={self.num_frames} — VideoMAE typically uses 8 or 16 frames. "
                f"Unusual values may cause unexpected behavior."
            )
        if self.image_size != 224:
            raise ValueError("VideoMAE preprocessing requires image_size=224.")
        if self.temporal_segments < 1:
            raise ValueError("temporal_segments must be at least 1.")
        if self.temporal_attention_heads < 1:
            raise ValueError("temporal_attention_heads must be at least 1.")
        if self.temporal_fusion_strategy not in {
            "spatial_only", "temporal_only", "concat"
        }:
            raise ValueError(
                "temporal_fusion_strategy must be spatial_only, temporal_only, or concat."
            )

    # ──────────────────────────────────────────────
    # Derived / computed
    # ──────────────────────────────────────────────
    @property
    def device(self) -> torch.device:
        """Auto-detect best available device."""
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    @property
    def checkpoint_path(self) -> str:
        return os.path.join(self.checkpoint_dir, self.checkpoint_name)

    @property
    def resume_checkpoint_path(self) -> str:
        return os.path.join(self.checkpoint_dir, self.resume_checkpoint_name)

    @property
    def class_names_path(self) -> str:
        return os.path.join(self.checkpoint_dir, self.class_names_file)

    @property
    def split_csv_path(self) -> str:
        if self.split_csv_override:
            return self.split_csv_override
        return os.path.join(self.output_dir, "dataset_split.csv")

    @property
    def training_history_path(self) -> str:
        return os.path.join(self.output_dir, "training_history.csv")

    @property
    def cross_dataset_results_path(self) -> str:
        return os.path.join(self.output_dir, "celebdf_v2_zero_shot.json")

    @property
    def effective_mixed_precision(self) -> bool:
        """Mixed precision is only used on CUDA devices."""
        return self.use_mixed_precision and self.device.type == "cuda"
