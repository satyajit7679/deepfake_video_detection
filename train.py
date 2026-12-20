"""
Training entry point for AI-Generated / Fake Video Detection using VideoMAE.

Trains exclusively on the FaceForensics++ (FF++) dataset.

Usage:
    python train.py
    python train.py --dataset_path /path/to/FaceForensics++_C23
    python train.py --epochs 10 --batch_size 2
    python train.py --resume outputs/checkpoints/best_model.pt

This script:
1. Validates the FaceForensics++ dataset path
2. Discovers and labels all videos (real / fake)
3. Creates or loads a reproducible train/val/test split CSV
4. Creates the VideoMAE model with a binary classification head
5. Creates DataLoaders from the split
6. Trains with early stopping and best model checkpointing
7. Evaluates on the held-out test set after training
8. Saves training history to CSV
"""

import os
import sys
import argparse
import random
import json
import numpy as np
import torch

from src.config import Config
from src.model import create_model
from src.data import (
    inspect_dataset,
    discover_ffpp_videos,
    classify_ffpp_path,
    create_split_csv,
    create_ffpp_dataloaders,
    load_split_csv,
    test_load_single_videos,
    create_cross_dataset_loader,
)
from src.engine import (
    train,
    evaluate,
    compute_class_weights,
    evaluate_cross_dataset,
    save_cross_dataset_results,
)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train VideoMAE for deepfake detection on FaceForensics++",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Path to the FaceForensics++ dataset root. "
             "Overrides FACEFORENSICS_DATASET_PATH env var and config default.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Maximum number of training epochs (default: 20).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Training batch size (default: 2).",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=None,
        help="Override the configured number of frames per clip.",
    )
    parser.add_argument(
        "--full_dataset",
        action="store_true",
        help="Disable debug video caps and use all discovered videos.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a checkpoint to resume training from.",
    )
    parser.add_argument(
        "--test_only",
        action="store_true",
        help="Skip training and only evaluate on the test set.",
    )
    parser.add_argument(
        "--inspect_only",
        action="store_true",
        help="Only inspect the dataset and exit (no training).",
    )
    parser.add_argument(
        "--celebdf_path",
        type=str,
        default=None,
        help="Path to the officially distributed Celeb-DF-v2 root.",
    )
    parser.add_argument(
        "--evaluate_celebdf",
        action="store_true",
        help="Run zero-shot Celeb-DF-v2 evaluation using best_model.pt.",
    )
    parser.add_argument(
        "--max_celebdf_videos",
        type=int,
        default=None,
        help="Optional deterministic cap for a debugging Celeb-DF-v2 run.",
    )
    return parser.parse_args()


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic behavior (may reduce performance slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validate_dataset(dataset_root: str, video_extensions: tuple) -> bool:
    """
    Validate that the dataset directory exists and contains video files.

    Checks:
        1. Directory exists
        2. Contains at least one video file (recursively)
        3. Every video is under a recognized real or fake directory
        4. Contains both real and fake videos
        5. Video files are readable (spot-check first file)

    Returns:
        True if validation passes, False otherwise.
    """
    print("\nDataset Validation")
    print("-" * 30)
    print(f"Root: {dataset_root}")

    # 1. Directory existence
    if not os.path.isdir(dataset_root):
        print(f"  ✗ ERROR: Directory does not exist: {dataset_root}")
        print()
        print("  Please ensure the FaceForensics++ dataset is available.")
        print("  You can set a custom path via:")
        print("    python train.py --dataset_path /your/path/to/FaceForensics++_C23")
        print("    or")
        print("    export FACEFORENSICS_DATASET_PATH=/your/path/to/FaceForensics++_C23")
        return False

    # 2. Count video files
    video_count = 0
    first_video = None
    for dirpath, _, filenames in os.walk(dataset_root):
        for fname in filenames:
            if fname.lower().endswith(video_extensions):
                video_count += 1
                if first_video is None:
                    first_video = os.path.join(dirpath, fname)

    if video_count == 0:
        print(f"  ✗ ERROR: No video files found (extensions: {video_extensions})")
        print(f"  Directory exists but contains no recognizable videos.")
        return False

    print(f"  ✓ Found {video_count} video files")

    # 3. Classify every video directory. Unknown directories are invalid rather
    # than silently excluded, since that could produce a biased training set.
    real_count = 0
    fake_count = 0
    fake_counts = {}
    unknown_count = 0
    unknown_folders = set()
    for dirpath, _, filenames in os.walk(dataset_root):
        video_files = [f for f in filenames if f.lower().endswith(video_extensions)]
        if not video_files:
            continue
        rel_path = os.path.relpath(dirpath, dataset_root)
        classification = classify_ffpp_path(rel_path)
        if classification is None:
            unknown_count += len(video_files)
            unknown_folders.add(rel_path)
        elif classification[0] == 0:
            real_count += len(video_files)
        else:
            fake_count += len(video_files)
            fake_counts[classification[1]] = (
                fake_counts.get(classification[1], 0) + len(video_files)
            )

    print(f"Real videos:       {real_count}")
    print(f"Fake videos:       {fake_count}")
    category_labels = {
        "face2face": "Face2Face",
        "deepfakes": "Deepfakes",
        "faceswap": "FaceSwap",
        "faceshifter": "FaceShifter",
        "neuraltextures": "NeuralTextures",
        "deepfakedetection": "DeepFakeDetection",
        "manipulated_sequences": "Manipulated sequences",
    }
    for category, count in sorted(fake_counts.items()):
        print(f"{category_labels.get(category, category) + ':':<22}{count}")

    if real_count == 0 or fake_count == 0:
        missing = "real" if real_count == 0 else "fake"
        if real_count == 0 and fake_count == 0:
            missing = "real and fake"
        print(f"\n  ✗ ERROR: No {missing} videos were discovered.")
        if real_count == 0:
            real_folder_names = {
                "original_sequences",
                "original",
                "real",
            }
            discovered_real_dirs = []
            for dirpath, _, _ in os.walk(dataset_root):
                if os.path.basename(dirpath).lower() in real_folder_names:
                    discovered_real_dirs.append(dirpath)
            if discovered_real_dirs:
                print(
                    "  Real-labelled directories were found, but contain no "
                    "supported video files:"
                )
                for directory in discovered_real_dirs:
                    print(f"    - {directory}")
            else:
                print(
                    "  No genuine-video directory was found. This export contains "
                    "only manipulation folders:"
                )
                print(
                    "    DeepFakeDetection, Deepfakes, Face2Face, FaceShifter, "
                    "FaceSwap, NeuralTextures"
                )
                print(
                    "  Add the official FF++ original_sequences videos to this "
                    "dataset root. Do not relabel a manipulation folder as real."
                )
        print("  Dataset validation failed; training cannot continue.")
        return False

    if unknown_count:
        print(
            f"\n  ✗ ERROR: {unknown_count} videos are in unrecognized directories:"
        )
        for folder in sorted(unknown_folders):
            print(f"    - {folder}")
        print("  Dataset validation failed; training cannot continue.")
        return False

    # 4. Spot-check readability of first video
    if first_video:
        import cv2
        cap = cv2.VideoCapture(first_video)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                print(f"  ✓ Video files are readable (tested: {os.path.basename(first_video)})")
            else:
                print(f"  ⚠ WARNING: Could not read frames from {os.path.basename(first_video)}")
        else:
            print(f"  ⚠ WARNING: Could not open {os.path.basename(first_video)}")

    print("\nDataset status: VALID\n")
    return True


def run_celebdf_evaluation(
    model,
    processor,
    config: Config,
    dataset_root: str,
    max_videos=None,
    ffpp_results=None,
):
    """Evaluate an FF++ checkpoint on Celeb-DF-v2 without fitting on it."""
    loader = create_cross_dataset_loader(
        "celebdf",
        dataset_root,
        config,
        processor,
        max_videos=max_videos,
    )
    if loader is None:
        raise RuntimeError("Celeb-DF-v2 loader could not be created.")

    cross_results = evaluate_cross_dataset(
        model,
        {"celebdf_v2": loader},
        config,
        save_dir=config.output_dir,
    )
    comparison = {}
    if ffpp_results is not None:
        comparison["faceforensicspp_test"] = ffpp_results
    comparison.update(cross_results)
    save_cross_dataset_results(
        comparison,
        config.cross_dataset_results_path,
        methodology={
            "checkpoint": config.checkpoint_path,
            "frame_count": config.num_frames,
            "image_size": config.image_size,
            "normalization": "VideoMAEImageProcessor from pretrained model",
            "training_on_celebdf": False,
            "fine_tuning_on_celebdf": False,
        },
    )
    return cross_results


def main():
    """Main training pipeline."""
    args = parse_args()

    # ──────────────────────────────────────────────
    # Configuration
    # ──────────────────────────────────────────────
    config = Config()

    # Override from CLI args
    if args.dataset_path:
        config.dataset_root = args.dataset_path
    if args.celebdf_path:
        config.celebdf_root = args.celebdf_path
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.num_frames is not None:
        config.num_frames = args.num_frames
    if args.full_dataset:
        config.max_train_videos = None
        config.max_val_videos = None

    print(f"\n{'='*60}")
    print("AI-Generated / Fake Video Detection — Training")
    print("Dataset: FaceForensics++ (exclusively)")
    print(f"{'='*60}")
    print(f"  Model:           {config.model_name}")
    print(f"  Device:          {config.device}")
    print(f"  Dataset root:    {config.dataset_root}")
    print(f"  Num frames:      {config.num_frames}")
    print(f"  Image size:      {config.image_size}")
    print(f"  Batch size:      {config.batch_size}")
    print(f"  Learning rate:   {config.learning_rate}")
    print(f"  Epochs:          {config.epochs}")
    print(f"  Freeze backbone: {config.freeze_backbone}")
    print(f"  Mixed precision: {config.effective_mixed_precision}")
    print(f"  Max train vids:  {config.max_train_videos}")
    print(f"  Max val vids:    {config.max_val_videos}")
    print(f"  Seed:            {config.seed}")
    print(f"  Output dir:      {config.output_dir}")
    print(f"  Checkpoint dir:  {config.checkpoint_dir}")
    print(f"{'='*60}\n")

    # ──────────────────────────────────────────────
    # Create output directories
    # ──────────────────────────────────────────────
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # ──────────────────────────────────────────────
    # Validate dataset
    # ──────────────────────────────────────────────
    if not validate_dataset(config.dataset_root, config.video_extensions):
        sys.exit(1)

    # ──────────────────────────────────────────────
    # Inspect dataset structure
    # ──────────────────────────────────────────────
    inspect_dataset(config.dataset_root, config.video_extensions)

    # ──────────────────────────────────────────────
    # Discover videos and assign labels
    # ──────────────────────────────────────────────
    videos = discover_ffpp_videos(config.dataset_root, config.video_extensions)

    if len(videos) == 0:
        print("ERROR: No videos found in the dataset directory.")
        print("Please check the dataset structure and video extensions.")
        sys.exit(1)

    # ──────────────────────────────────────────────
    # Inspect-only mode
    # ──────────────────────────────────────────────
    if args.inspect_only:
        print("Inspect-only mode. Exiting without training.")
        return

    # ──────────────────────────────────────────────
    # Create or load the split CSV
    # ──────────────────────────────────────────────
    csv_path = create_split_csv(videos, config)

    # ──────────────────────────────────────────────
    # Set seeds
    # ──────────────────────────────────────────────
    set_seed(config.seed)
    print("Random seeds set for reproducibility.\n")

    # ──────────────────────────────────────────────
    # Create model and processor
    # ──────────────────────────────────────────────
    model, processor = create_model(config)
    print()

    # ──────────────────────────────────────────────
    # Test single video loading
    # ──────────────────────────────────────────────
    test_load_single_videos(videos, config, processor)

    # ──────────────────────────────────────────────
    # Create data loaders
    # ──────────────────────────────────────────────
    train_loader, val_loader, test_loader = create_ffpp_dataloaders(
        csv_path, config, processor
    )
    print()

    # ──────────────────────────────────────────────
    # Resume from checkpoint if requested
    # ──────────────────────────────────────────────
    resume_checkpoint = None
    if args.resume:
        if not os.path.exists(args.resume):
            print(f"ERROR: Resume checkpoint not found: {args.resume}")
            sys.exit(1)
        print(f"Resuming from checkpoint: {args.resume}")
        from src.model import load_checkpoint
        model, processor, ckpt_meta = load_checkpoint(args.resume, config.device)
        resume_checkpoint = ckpt_meta
        print(f"  Resumed from epoch {ckpt_meta.get('epoch', '?')}\n")

    # ──────────────────────────────────────────────
    # Test-only mode
    # ──────────────────────────────────────────────
    if args.test_only:
        ckpt_meta_test = None
        if args.resume:
            print("Evaluating resumed checkpoint on test set...\n")
            ckpt_meta_test = resume_checkpoint
        elif os.path.exists(config.checkpoint_path):
            print(f"Loading best checkpoint for test evaluation: {config.checkpoint_path}")
            from src.model import load_checkpoint
            model, processor, ckpt_meta_test = load_checkpoint(config.checkpoint_path, config.device)
        else:
            print("WARNING: No checkpoint found. Evaluating current model state.")

        # Sync shape-critical config fields with the checkpoint so the test
        # DataLoader produces tensors whose dimensions match the loaded model.
        # Mismatches cause runtime errors in VideoMAE's patch-embedding layer:
        #   • temporal_model_enabled mismatch → "too many values to unpack"
        #   • num_frames / image_size mismatch → position embedding size error
        if ckpt_meta_test is not None:
            _SYNC_FIELDS = {
                "temporal_model_enabled": False,
                "num_frames": 8,
                "image_size": 224,
                "temporal_segments": 4,
            }
            needs_reload = False
            for field, default in _SYNC_FIELDS.items():
                ckpt_val = ckpt_meta_test.get(field, default)
                cfg_val = getattr(config, field, default)
                if cfg_val != ckpt_val:
                    print(
                        f"  [INFO] Updating config.{field}: "
                        f"{cfg_val} → {ckpt_val} (to match checkpoint)"
                    )
                    setattr(config, field, ckpt_val)
                    needs_reload = True
            if needs_reload:
                # Recreate the test loader so tensor shapes match the model.
                _, _, test_loader = create_ffpp_dataloaders(csv_path, config, processor)

        results = evaluate(
            model=model,
            test_loader=test_loader,
            config=config,
            save_dir=config.output_dir,
        )

        metrics_path = os.path.join(config.output_dir, "baseline_metrics.json")
        serializable_results = {
            key: value for key, value in results.items()
            if key not in {"confusion_matrix", "all_probs", "all_labels", "all_preds"}
        }
        serializable_results["confusion_matrix"] = results["confusion_matrix"].tolist()
        with open(metrics_path, "w", encoding="utf-8") as metrics_file:
            json.dump(serializable_results, metrics_file, indent=2, default=str)
        with open(os.path.join(config.output_dir, "training_config.json"), "w", encoding="utf-8") as config_file:
            json.dump(config.__dict__, config_file, indent=2, default=str)
        print(f"  Baseline metrics:  {metrics_path}")
        if args.evaluate_celebdf or config.celebdf_root:
            if not config.celebdf_root:
                raise SystemExit("--evaluate_celebdf requires --celebdf_path or CELEBDF_V2_PATH.")
            run_celebdf_evaluation(
                model,
                processor,
                config,
                config.celebdf_root,
                args.max_celebdf_videos,
                results,
            )
        return

    # ──────────────────────────────────────────────
    # Compute class weights for imbalanced data
    # ──────────────────────────────────────────────
    train_samples = load_split_csv(csv_path, "train")
    train_labels = [label for _, label in train_samples]
    class_weights = compute_class_weights(
        train_labels, num_classes=config.num_labels, device=config.device
    )

    # ──────────────────────────────────────────────
    # Train
    # ──────────────────────────────────────────────
    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        class_weights=class_weights,
        resume_checkpoint=resume_checkpoint,
    )

    # ──────────────────────────────────────────────
    # Load best checkpoint for evaluation
    # ──────────────────────────────────────────────
    if os.path.exists(config.checkpoint_path):
        print("Loading best checkpoint for test evaluation...")
        from src.model import load_checkpoint
        model, processor, _ = load_checkpoint(config.checkpoint_path, config.device)
    else:
        print("WARNING: No checkpoint found. Evaluating current model state.")

    # ──────────────────────────────────────────────
    # Evaluate on test set
    # ──────────────────────────────────────────────
    results = evaluate(
        model=model,
        test_loader=test_loader,
        config=config,
        save_dir=config.output_dir,
    )

    if args.evaluate_celebdf or config.celebdf_root:
        if not config.celebdf_root:
            raise SystemExit("--evaluate_celebdf requires --celebdf_path or CELEBDF_V2_PATH.")
        run_celebdf_evaluation(
            model,
            processor,
            config,
            config.celebdf_root,
            args.max_celebdf_videos,
            results,
        )

    # ──────────────────────────────────────────────
    # Final summary
    # ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Training and evaluation complete!")
    print(f"{'='*60}")
    print(f"  Dataset:           FaceForensics++ (exclusively)")
    print(f"  Dataset root:      {config.dataset_root}")
    print(f"  Split CSV:         {config.split_csv_path}")
    print(f"  Training history:  {config.training_history_path}")
    print(f"  Best checkpoint:   {config.checkpoint_path}")
    print(f"  Class names:       {config.class_names_path}")
    print(f"  Confusion matrix:  {os.path.join(config.output_dir, 'confusion_matrix.png')}")
    print(f"  Test accuracy:     {results['accuracy']:.4f}")
    print(f"  Test precision:    {results['precision']:.4f}")
    print(f"  Test recall:       {results['recall']:.4f}")
    print(f"  Test F1-score:     {results['f1']:.4f}")
    print(f"{'='*60}")
    print()
    print("To run the Flask inference app:")
    print("  python app.py")


if __name__ == "__main__":
    main()
