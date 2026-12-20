"""
Training, validation, and evaluation engine.

This module contains:
- Training loop with mixed precision and gradient accumulation
- Validation loop
- Early stopping logic
- Full training orchestrator
- Test evaluation with video-level prediction aggregation
- Confusion matrix generation
- Training history CSV export
"""

import os
import csv
import json
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,   # ADDED
    roc_curve,        # ADDED
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .config import Config
from .model import save_checkpoint, restore_training_state, save_resume_checkpoint


class EarlyStopping:
    """Early stopping to halt training when validation loss stops improving."""

    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


def compute_class_weights(
    train_labels: List[int],
    num_classes: int = 2,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for imbalanced datasets.

    For FF++ with ~1000 real and ~6000 fake:
        weight_real  = 7000 / (2 * 1000) = 3.5
        weight_fake  = 7000 / (2 * 6000) = 0.583

    Args:
        train_labels: List of integer labels from the training set.
        num_classes: Number of classes.
        device: Device for the weight tensor.

    Returns:
        Tensor of shape (num_classes,) with per-class weights.
    """
    from collections import Counter
    counts = Counter(train_labels)
    total = len(train_labels)

    weights = []
    for c in range(num_classes):
        count = counts.get(c, 1)  # avoid division by zero
        weights.append(total / (num_classes * count))

    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    if device is not None:
        weight_tensor = weight_tensor.to(device)

    print(f"  Class weights: {dict(enumerate(weights))}")
    return weight_tensor


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler=None,
    use_amp: bool = False,
    gradient_accumulation_steps: int = 1,
    gradient_clip_max_norm: float = 1.0,  # ADDED: gradient clipping max norm
) -> Tuple[float, float]:
    """
    Run one training epoch.

    Uses the external criterion (with class weights) instead of the
    model's built-in loss, which does not support class weighting.

    Args:
        model: The VideoMAE model.
        dataloader: Training DataLoader.
        optimizer: Optimizer instance.
        criterion: Loss function (CrossEntropyLoss with class weights).
        device: Training device.
        scaler: GradScaler for mixed precision (None if not using AMP).
        use_amp: Whether to use automatic mixed precision.
        gradient_accumulation_steps: Accumulate gradients over N batches.
        gradient_clip_max_norm: Max norm for gradient clipping (0.0 = no clipping).

    Returns:
        Tuple of (average_loss, accuracy).
    """
    model.train()
    if len(dataloader) == 0:
        raise RuntimeError("Training DataLoader is empty.")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1.")
    running_loss = 0.0
    correct = 0
    total = 0
    valid_batch_count = 0
    skipped_batch_count = 0
    optimizer_steps = 0
    accumulated_valid_batches = 0
    optimizer.zero_grad()

    progress = tqdm(dataloader, desc="  Training", leave=False)

    for batch in progress:
        if batch is None:
            skipped_batch_count += 1
            continue

        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        accumulated_valid_batches += 1
        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type=device.type):
                outputs = model(pixel_values=pixel_values)
                loss = criterion(outputs.logits, labels) / gradient_accumulation_steps

            scaler.scale(loss).backward()

            if accumulated_valid_batches == gradient_accumulation_steps:
                scaler.unscale_(optimizer)  # ADDED
                if gradient_clip_max_norm > 0.0:  # ADDED
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_max_norm)  # ADDED
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                optimizer_steps += 1
                accumulated_valid_batches = 0
        else:
            outputs = model(pixel_values=pixel_values)
            loss = criterion(outputs.logits, labels) / gradient_accumulation_steps
            loss.backward()

            if accumulated_valid_batches == gradient_accumulation_steps:
                if gradient_clip_max_norm > 0.0:  # ADDED
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_max_norm)  # ADDED
                optimizer.step()
                optimizer.zero_grad()
                optimizer_steps += 1
                accumulated_valid_batches = 0

        running_loss += loss.item() * gradient_accumulation_steps
        valid_batch_count += 1
        preds = outputs.logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix({
            "loss": f"{running_loss / valid_batch_count:.4f}",
            "acc": f"{correct / max(total, 1):.4f}",
        })

    # Flush any remaining accumulated gradients
    if accumulated_valid_batches > 0:
        # Losses were scaled for a full accumulation group. Rescale the
        # incomplete group's gradients so it has the same mean-loss weight.
        if accumulated_valid_batches != gradient_accumulation_steps:
            scale = gradient_accumulation_steps / accumulated_valid_batches
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
        if use_amp and scaler is not None:
            scaler.unscale_(optimizer)  # ADDED
            if gradient_clip_max_norm > 0.0:  # ADDED
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_max_norm)  # ADDED
            scaler.step(optimizer)
            scaler.update()
            optimizer_steps += 1
        else:
            if gradient_clip_max_norm > 0.0:  # ADDED
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_max_norm)  # ADDED
            optimizer.step()
            optimizer_steps += 1
        optimizer.zero_grad()

    if valid_batch_count == 0:
        raise RuntimeError(
            "Training DataLoader produced no valid batches. "
            f"Skipped batches: {skipped_batch_count}."
        )

    avg_loss = running_loss / valid_batch_count
    accuracy = correct / max(total, 1)
    print(
        f"  Batches — valid: {valid_batch_count}, skipped: {skipped_batch_count}, "
        f"optimizer steps: {optimizer_steps}, average loss: {avg_loss:.4f}"
    )

    return avg_loss, accuracy


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[float, float]:
    """
    Run validation.

    Uses the external criterion to compute loss (consistent with training).

    Args:
        model: The VideoMAE model.
        dataloader: Validation DataLoader.
        criterion: Loss function (same as training, for comparable loss values).
        device: Device.
        use_amp: Whether to use AMP.

    Returns:
        Tuple of (average_loss, accuracy).
    """
    model.eval()
    if len(dataloader) == 0:
        raise RuntimeError("Validation DataLoader is empty.")
    running_loss = 0.0
    correct = 0
    total = 0
    valid_batch_count = 0
    skipped_batch_count = 0

    progress = tqdm(dataloader, desc="  Validation", leave=False)

    for batch in progress:
        if batch is None:
            skipped_batch_count += 1
            continue

        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        if use_amp and device.type == "cuda":
            with torch.amp.autocast(device_type=device.type):
                outputs = model(pixel_values=pixel_values)
                loss = criterion(outputs.logits, labels)
        else:
            outputs = model(pixel_values=pixel_values)
            loss = criterion(outputs.logits, labels)

        running_loss += loss.item()
        valid_batch_count += 1
        preds = outputs.logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    if valid_batch_count == 0:
        raise RuntimeError(
            "Validation DataLoader produced no valid batches. "
            f"Skipped batches: {skipped_batch_count}."
        )
    avg_loss = running_loss / valid_batch_count
    accuracy = correct / max(total, 1)
    print(
        f"  Validation batches — valid: {valid_batch_count}, "
        f"skipped: {skipped_batch_count}, average loss: {avg_loss:.4f}"
    )

    return avg_loss, accuracy


def train(
    model: nn.Module,
    train_loader,
    val_loader,
    config: Config,
    class_weights: Optional[torch.Tensor] = None,
    resume_checkpoint: Optional[Dict] = None,
) -> Dict:
    """
    Full training pipeline with early stopping and best model checkpointing.

    Args:
        model: VideoMAE model.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        config: Project configuration.
        class_weights: Optional tensor of per-class weights for imbalanced data.

    Returns:
        Dictionary with training history.
    """
    device = config.device
    model.to(device)

    # MODIFIED: Use differential learning rates for encoder vs classifier
    from .model import get_parameter_groups  # ADDED
    param_groups = get_parameter_groups(model, config)  # ADDED
    if len(param_groups) > 0:  # ADDED
        optimizer = torch.optim.AdamW(  # MODIFIED
            param_groups,  # MODIFIED
            weight_decay=config.weight_decay,
        )
    else:  # ADDED
        # Fallback if no trainable parameters found  # ADDED
        optimizer = torch.optim.AdamW(  # ADDED
            filter(lambda p: p.requires_grad, model.parameters()),  # ADDED
            lr=config.learning_rate,  # ADDED
            weight_decay=config.weight_decay,  # ADDED
        )  # ADDED

    # MODIFIED: Use max LR from param groups for scheduler
    max_lr = max(pg.get("lr", config.learning_rate) for pg in optimizer.param_groups)  # MODIFIED
    # Learning rate scheduler (cosine annealing)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
        eta_min=max_lr * 0.01,  # MODIFIED
    )

    # Loss function with optional class weights for imbalanced data
    if class_weights is not None:
        class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"  Using weighted CrossEntropyLoss")
    else:
        criterion = nn.CrossEntropyLoss()

    # Mixed precision scaler — only create when CUDA is available
    use_amp = config.effective_mixed_precision
    if use_amp:
        scaler = torch.amp.GradScaler(device=device.type)
    else:
        scaler = None

    # Early stopping
    early_stopping = EarlyStopping(patience=config.patience)

    # Training history
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = 0.0
    best_val_loss = float("inf")
    start_epoch = 0
    dataset_manifest = None
    if os.path.exists(config.split_csv_path):
        with open(config.split_csv_path, "r", newline="") as split_file:
            first_row = next(csv.DictReader(split_file), None)
            if first_row:
                dataset_manifest = first_row.get("dataset_manifest")

    if resume_checkpoint is not None:
        expected_manifest = resume_checkpoint.get("dataset_manifest")
        if expected_manifest and dataset_manifest != expected_manifest:
            raise ValueError(
                "Resume checkpoint dataset manifest does not match the current split."
            )
        restore_training_state(
            resume_checkpoint, model, optimizer, scheduler, scaler
        )
        start_epoch = int(resume_checkpoint.get("epoch", -1)) + 1
        best_val_loss = float(resume_checkpoint.get("best_val_loss", float("inf")))
        best_val_acc = float(resume_checkpoint.get("best_val_accuracy", 0.0))
        early_stopping.counter = int(
            resume_checkpoint.get("early_stopping_counter", 0)
        )
        early_stopping.best_loss = resume_checkpoint.get("early_stopping_best_loss")
        print(
            f"  Restored epoch {start_epoch}; best val accuracy={best_val_acc:.4f}, "
            f"best val loss={best_val_loss:.4f}"
        )

    print(f"\n{'='*60}")
    print(f"Training Configuration")
    print(f"{'='*60}")
    print(f"  Device:          {device}")
    print(f"  Epochs:          {config.epochs}")
    print(f"  Batch size:      {config.batch_size}")
    print(f"  Encoder LR:      {config.encoder_learning_rate}")  # MODIFIED
    print(f"  Classifier LR:   {config.learning_rate}")  # MODIFIED
    print(f"  Mixed precision: {use_amp}")
    print(f"  Grad accum:      {config.gradient_accumulation_steps}")
    print(f"  Early stopping:  patience={config.patience}")
    print(f"{'='*60}\n")

    if start_epoch >= config.epochs:
        raise ValueError(
            f"Resume checkpoint is at epoch {start_epoch}; "
            f"configured total epochs is {config.epochs}."
        )

    for epoch in range(start_epoch, config.epochs):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch + 1}/{config.epochs} (lr={current_lr:.2e})")

        # Train
        train_loss, train_acc = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            gradient_clip_max_norm=config.gradient_clip_max_norm,  # ADDED
        )

        # Validate
        val_loss, val_acc = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
        )

        # Update scheduler
        scheduler.step()

        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        elapsed = time.time() - epoch_start

        print(f"  Train — Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"  Val   — Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
        print(f"  Time: {elapsed:.1f}s")

        # Save best model
        is_best = val_loss < best_val_loss or (
            val_loss == best_val_loss and val_acc > best_val_acc
        )
        if is_best:
            best_val_acc = val_acc
            best_val_loss = val_loss
            save_checkpoint(model, config, epoch + 1, val_loss, val_acc)
            print(f"  ★ New best model! (val_acc={val_acc:.4f})")

        # Early stopping check
        should_stop = early_stopping(val_loss)

        save_resume_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            config=config,
            epoch=epoch,
            best_val_loss=best_val_loss,
            best_val_accuracy=best_val_acc,
            early_stopping_counter=early_stopping.counter,
            early_stopping_best_loss=early_stopping.best_loss,
            dataset_manifest=dataset_manifest,
        )

        if should_stop:
            print(f"\n  Early stopping triggered after {epoch + 1} epochs.")
            break

        print()

    print(f"\n{'='*60}")
    print(f"Training complete. Best val accuracy: {best_val_acc:.4f}")
    print(f"{'='*60}\n")

    # Save training history to CSV
    save_training_history(history, config.training_history_path)

    return history


@torch.no_grad()
def evaluate(
    model: nn.Module,
    test_loader,
    config: Config,
    save_dir: Optional[str] = None,
) -> Dict:
    """
    Evaluate the model on the test set with video-level metrics.

    Since the DataLoader returns one sample per video (each video is one clip),
    predictions are already at the video level.

    For multi-clip inference, use the VideoPredictor class instead.

    Args:
        model: Trained VideoMAE model.
        test_loader: Test DataLoader.
        config: Project configuration.
        save_dir: Directory to save the confusion matrix plot.

    Returns:
        Dictionary with evaluation metrics.
    """
    device = config.device
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    feature_differences = []
    feature_cosine_similarities = []
    inference_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print("Evaluating on test set...")
    progress = tqdm(test_loader, desc="  Testing", leave=False)

    for batch in progress:
        if batch is None:
            continue

        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        if config.effective_mixed_precision:
            with torch.amp.autocast(device_type=device.type):
                outputs = model(pixel_values=pixel_values)
        else:
            outputs = model(pixel_values=pixel_values)

        probs = torch.softmax(outputs.logits, dim=-1)
        preds = probs.argmax(dim=-1)
        if hasattr(outputs, "segment_features"):
            features = outputs.segment_features
            if features.shape[1] > 1:
                feature_differences.extend(
                    torch.linalg.vector_norm(
                        features[:, 1:] - features[:, :-1], dim=-1
                    ).detach().cpu().flatten().tolist()
                )
                feature_cosine_similarities.extend(
                    torch.nn.functional.cosine_similarity(
                        features[:, 1:], features[:, :-1], dim=-1
                    ).detach().cpu().flatten().tolist()
                )

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    if len(all_labels) == 0:
        raise RuntimeError("Test DataLoader produced no valid samples.")
    inference_seconds = time.perf_counter() - inference_start
    peak_memory_bytes = (
        torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else 0
    )

    # Compute metrics (zero_division=0 prevents warnings if a class is never predicted)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", pos_label=1, zero_division=0
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )

    # Classification report
    report = classification_report(
        all_labels, all_preds,
        target_names=config.class_names,
        digits=4,
        zero_division=0,
    )

    # ADDED: ROC-AUC (using continuous fake-class probabilities)
    try:
        if len(np.unique(all_labels)) > 1:
            # Use fake-class probability (index 1) for ROC-AUC
            y_fake_prob = all_probs[:, 1]
            roc_auc = roc_auc_score(all_labels, y_fake_prob)

            # ADDED: Equal Error Rate (EER)
            fpr, tpr, thresholds = roc_curve(all_labels, y_fake_prob)
            fnr = 1 - tpr
            # Find the point where FPR ≈ FNR via interpolation
            eer_index = np.nanargmin(np.abs(fpr - fnr))
            eer = (fpr[eer_index] + fnr[eer_index]) / 2.0
        else:
            roc_auc = float('nan')
            eer = float('nan')
            warnings.warn("ROC-AUC undefined: only one class present in test set.")
    except Exception as e:
        roc_auc = float('nan')
        eer = float('nan')
        warnings.warn(f"ROC-AUC / EER calculation failed: {e}")

    print(f"\n{'='*60}")
    print("Test Results")
    print(f"{'='*60}")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-score:  {f1:.4f}")
    print(f"  Macro F1:  {macro_f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")  # ADDED
    print(f"  EER:       {eer:.4f}")  # ADDED
    print(f"\nClassification Report:\n{report}")

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    effective_save_dir = save_dir or config.checkpoint_dir  # EXISTING
    _plot_confusion_matrix(cm, config.class_names, effective_save_dir)

    # ADDED: Plot ROC curve when ROC-AUC is valid
    if not np.isnan(roc_auc):
        _plot_roc_curve(all_labels, all_probs, effective_save_dir)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,  # ADDED
        "eer": eer,  # ADDED
        "classification_report": report,
        "confusion_matrix": cm,
        "all_probs": all_probs,  # ADDED: for downstream ROC plotting
        "all_labels": all_labels,  # ADDED
        "all_preds": all_preds,  # ADDED
        "inference_seconds": inference_seconds,
        "inference_latency_ms_per_video": (
            inference_seconds / len(all_labels) * 1000.0
        ),
        "peak_gpu_memory_mb": peak_memory_bytes / (1024 ** 2),
        "temporal_statistics": {
            "mean_feature_difference": (
                float(np.mean(feature_differences))
                if feature_differences else None
            ),
            "mean_cosine_similarity": (
                float(np.mean(feature_cosine_similarities))
                if feature_cosine_similarities else None
            ),
            "num_feature_transitions": len(feature_differences),
        },
    }


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list,
    save_dir: str,
):
    """Save a confusion matrix heatmap as an image."""
    os.makedirs(save_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix — Video-Level Predictions", fontsize=14)
    plt.tight_layout()

    save_path = os.path.join(save_dir, "confusion_matrix.png")
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix saved: {save_path}")


# ADDED: ROC curve plotting function
def _plot_roc_curve(
    all_labels: np.ndarray,
    all_probs: np.ndarray,
    save_dir: str,
):
    """Save ROC curve plot."""
    os.makedirs(save_dir, exist_ok=True)

    # Use fake-class probability (index 1) for ROC curve
    y_fake_prob = all_probs[:, 1]
    fpr, tpr, _ = roc_curve(all_labels, y_fake_prob)
    auc_val = roc_auc_score(all_labels, y_fake_prob)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--", label="Random classifier")

    # ADDED: Mark EER point
    fnr = 1 - tpr
    eer_index = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_index] + fnr[eer_index]) / 2.0
    ax.plot(fpr[eer_index], tpr[eer_index], "ro", markersize=8, label=f"EER = {eer:.4f}")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Video-Level Predictions", fontsize=14)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(save_dir, "roc_curve.png")
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  ROC curve saved: {save_path}")


# ADDED: Cross-dataset evaluation function
def evaluate_cross_dataset(
    model: nn.Module,
    dataset_loaders: Dict[str, "DataLoader"],
    config: Config,
    save_dir: Optional[str] = None,
) -> Dict[str, Dict]:
    """
    Evaluate model across multiple datasets.

    Args:
        model: Trained model.
        dataset_loaders: Dict mapping dataset_name -> DataLoader.
        config: Configuration.
        save_dir: Directory for saving results.

    Returns:
        Dict mapping dataset_name -> metrics_dict.
    """
    results = {}

    print(f"\n{'='*60}")
    print("Cross-Dataset Evaluation")
    print(f"{'='*60}\n")

    for dataset_name, loader in dataset_loaders.items():
        print(f"\n--- Evaluating on: {dataset_name} ---")

        # Create per-dataset save directory if save_dir is specified
        ds_save_dir = None
        if save_dir is not None:
            ds_save_dir = os.path.join(save_dir, dataset_name)
            os.makedirs(ds_save_dir, exist_ok=True)

        metrics = evaluate(
            model=model,
            test_loader=loader,
            config=config,
            save_dir=ds_save_dir,
        )
        results[dataset_name] = metrics

    # Print summary table
    print(f"\n{'='*60}")
    print("Cross-Dataset Summary")
    print(f"{'='*60}")
    print(f"  {'Dataset':<25} {'Acc':>8} {'F1':>8} {'AUC':>8} {'EER':>8}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for name, m in results.items():
        print(
            f"  {name:<25} "
            f"{m['accuracy']:>8.4f} "
            f"{m['f1']:>8.4f} "
            f"{m.get('roc_auc', float('nan')):>8.4f} "
            f"{m.get('eer', float('nan')):>8.4f}"
        )
    print(f"{'='*60}\n")

    return results


def save_cross_dataset_results(
    results: Dict[str, Dict],
    path: str,
    methodology: Optional[Dict] = None,
) -> None:
    """Persist JSON-safe cross-dataset metrics and experiment metadata."""
    serializable = {}
    for dataset_name, metrics in results.items():
        serializable[dataset_name] = {
            key: (
                value.tolist()
                if isinstance(value, np.ndarray)
                else value
            )
            for key, value in metrics.items()
            if key not in {"all_probs", "all_labels", "all_preds"}
        }
    payload = {
        "experiment": "zero_shot_cross_dataset",
        "training_dataset": "FaceForensics++",
        "evaluation_dataset": "Celeb-DF-v2",
        "trained_on_evaluation_dataset": False,
        "fine_tuned_on_evaluation_dataset": False,
        "methodology": methodology or {},
        "results": serializable,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2, default=str)
    print(f"  Cross-dataset results saved: {path}")


def save_training_history(history: Dict, csv_path: str):
    """
    Save training history to a CSV file.

    The CSV contains one row per epoch with columns:
    epoch, train_loss, train_acc, val_loss, val_acc, lr

    Args:
        history: Dictionary with lists of per-epoch metrics.
        csv_path: Path to write the CSV file.
    """
    parent_dir = os.path.dirname(csv_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    num_epochs = len(history.get("train_loss", []))
    if num_epochs == 0:
        return

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])
        for i in range(num_epochs):
            writer.writerow([
                i + 1,
                f"{history['train_loss'][i]:.6f}",
                f"{history['train_acc'][i]:.6f}",
                f"{history['val_loss'][i]:.6f}",
                f"{history['val_acc'][i]:.6f}",
                f"{history['lr'][i]:.2e}",
            ])

    print(f"  Training history saved: {csv_path}")
