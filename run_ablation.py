"""Run controlled VideoMAE ablation experiments.

All experiments use one immutable FF++ split.  Each run gets an isolated
output directory, checkpoint, metrics file, and seed, which makes the results
safe to compare and rerun.

Example:
    python run_ablation.py --dataset_path C:\\data\\FaceForensics++_C23
    python run_ablation.py --epochs 3 --seeds 42 43 --full_dataset
"""

import argparse
import csv
import json
import os
import random
import time
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.config import Config
from src.data import (
    create_ffpp_dataloaders,
    create_cross_dataset_loader,
    create_split_csv,
    discover_ffpp_videos,
    load_split_csv,
)
from src.engine import (
    compute_class_weights,
    evaluate,
    train,
)
from src.model import create_model, load_checkpoint
from src.predictor import VideoPredictor


@dataclass(frozen=True)
class Experiment:
    identifier: str
    description: str
    temporal_model_enabled: bool = False
    temporal_fusion_strategy: str = "concat"
    use_face_cropping: bool = False
    num_clips_for_inference: int = 1
    freeze_backbone: bool = False
    num_frames: Optional[int] = None
    reuse: Optional[str] = None


EXPERIMENTS = (
    Experiment("A0", "VideoMAE baseline"),
    Experiment("A1", "VideoMAE + face cropping", use_face_cropping=True),
    Experiment("A2", "VideoMAE + multi-clip inference", reuse="A0"),
    Experiment(
        "A3",
        "VideoMAE + genuine temporal feature analysis",
        temporal_model_enabled=True,
        temporal_fusion_strategy="temporal_only",
    ),
    Experiment(
        "A4",
        "VideoMAE + spatial-temporal fusion",
        temporal_model_enabled=True,
        temporal_fusion_strategy="concat",
    ),
    Experiment(
        "A5",
        "Full proposed model",
        temporal_model_enabled=True,
        temporal_fusion_strategy="concat",
        use_face_cropping=True,
        num_clips_for_inference=4,
    ),
    Experiment(
        "B1",
        "Frozen encoder",
        freeze_backbone=True,
    ),
    Experiment("B2", "Full encoder fine-tuning"),
    Experiment("C1", "Eight sampled frames", num_frames=8),
    Experiment("C2", "Sixteen sampled frames", num_frames=16),
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--output_dir", default="outputs/ablation")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--experiments", nargs="+", default=None)
    parser.add_argument("--full_dataset", action="store_true")
    parser.add_argument("--celebdf_path", default=None)
    return parser.parse_args()


def _experiment_by_id(identifier: str) -> Experiment:
    for experiment in EXPERIMENTS:
        if experiment.identifier == identifier:
            return experiment
    raise ValueError(f"Unknown ablation experiment: {identifier}")


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _predictor_metrics(
    predictor: VideoPredictor,
    samples: Iterable,
) -> Dict:
    labels = []
    predictions = []
    probabilities = []
    temporal_stats = []
    started = time.perf_counter()
    for path, label in samples:
        result = predictor.predict_video(path)
        labels.append(label)
        predictions.append(1 if result["prediction"] == "fake" else 0)
        probabilities.append(result["probabilities"].get("fake", 0.0))
        if result.get("temporal_stats"):
            temporal_stats.append(result["temporal_stats"])

    if not labels:
        raise RuntimeError("Ablation inference produced no valid predictions.")
    labels_array = np.asarray(labels)
    predictions_array = np.asarray(predictions)
    probabilities_array = np.asarray(probabilities)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels_array,
        predictions_array,
        average="binary",
        pos_label=1,
        zero_division=0,
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels_array, predictions_array, average="macro", zero_division=0
    )
    elapsed = time.perf_counter() - started
    return {
        "accuracy": accuracy_score(labels_array, predictions_array),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": macro_f1,
        "roc_auc": (
            roc_auc_score(labels_array, probabilities_array)
            if len(np.unique(labels_array)) > 1
            else float("nan")
        ),
        "confusion_matrix": confusion_matrix(
            labels_array, predictions_array
        ),
        "inference_seconds": elapsed,
        "inference_latency_ms_per_video": (
            elapsed / len(labels) * 1000.0
        ),
        "temporal_statistics": temporal_stats,
        "num_videos": len(labels),
    }


def _save_confusion_matrix(matrix: np.ndarray, path: str) -> None:
    """Save a small confusion-matrix image for inference-only ablations."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure, axis = plt.subplots(figsize=(4, 4))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, int(matrix[row, column]), ha="center", va="center")
    axis.set(
        xlabel="Predicted label",
        ylabel="True label",
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["real", "fake"],
        yticklabels=["real", "fake"],
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _make_config(
    base: Config,
    experiment: Experiment,
    seed: int,
    split_csv: str,
    run_dir: str,
    args: argparse.Namespace,
) -> Config:
    config = replace(
        base,
        seed=seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=run_dir,
        checkpoint_dir=os.path.join(run_dir, "checkpoints"),
        split_csv_override=split_csv,
        temporal_model_enabled=experiment.temporal_model_enabled,
        temporal_fusion_strategy=experiment.temporal_fusion_strategy,
        use_face_cropping=experiment.use_face_cropping,
        num_clips_for_inference=experiment.num_clips_for_inference,
        freeze_backbone=experiment.freeze_backbone,
        num_frames=experiment.num_frames or base.num_frames,
    )
    if args.full_dataset:
        config.max_train_videos = None
        config.max_val_videos = None
    return config


def _run_one(
    experiment: Experiment,
    seed: int,
    base: Config,
    split_csv: str,
    args: argparse.Namespace,
    completed: Dict[str, Dict],
) -> Dict:
    key = f"{experiment.identifier}_seed{seed}"
    run_dir = os.path.join(args.output_dir, key)
    config = _make_config(base, experiment, seed, split_csv, run_dir, args)
    set_seed(seed)

    if experiment.reuse:
        source_key = f"{experiment.reuse}_seed{seed}"
        if source_key not in completed:
            raise RuntimeError(f"{key} requires completed run {source_key}.")
        checkpoint_path = completed[source_key]["checkpoint_path"]
        test_samples = load_split_csv(split_csv, "test")
        predictor = VideoPredictor(
            checkpoint_path,
            device=config.device,
            num_clips=experiment.num_clips_for_inference,
            config=config,
        )
        metrics = _predictor_metrics(predictor, test_samples)
        metrics["checkpoint_path"] = checkpoint_path
        metrics["experiment"] = experiment.identifier
        metrics["description"] = experiment.description
        metrics["seed"] = seed
        metrics["configuration"] = config.__dict__.copy()
        _save_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]),
            os.path.join(run_dir, "confusion_matrix.png"),
        )
        with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, default=_json_safe)
        return metrics

    model, processor = create_model(config)
    train_loader, val_loader, test_loader = create_ffpp_dataloaders(
        split_csv, config, processor
    )
    train_samples = load_split_csv(split_csv, "train")
    if config.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(config.device)
    train_started = time.perf_counter()
    train(
        model,
        train_loader,
        val_loader,
        config,
        class_weights=compute_class_weights(
            [label for _, label in train_samples],
            config.num_labels,
            config.device,
        ),
    )
    train_seconds = time.perf_counter() - train_started
    train_peak_memory_mb = (
        torch.cuda.max_memory_allocated(config.device) / (1024 ** 2)
        if config.device.type == "cuda"
        else 0.0
    )
    checkpoint_path = config.checkpoint_path
    model, processor, _ = load_checkpoint(checkpoint_path, config.device)
    metrics = evaluate(model, test_loader, config, save_dir=run_dir)
    metrics = {
        key: value
        for key, value in metrics.items()
        if key not in {"all_probs", "all_labels", "all_preds"}
    }
    metrics["peak_gpu_memory_mb"] = max(
        train_peak_memory_mb,
        float(metrics.get("peak_gpu_memory_mb", 0.0)),
    )
    metrics.update({
        "experiment": experiment.identifier,
        "description": experiment.description,
        "seed": seed,
        "checkpoint_path": checkpoint_path,
        "training_seconds": train_seconds,
        "configuration": config.__dict__.copy(),
    })
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=_json_safe)
    return metrics


def _write_summary(results: List[Dict], output_dir: str) -> None:
    csv_path = os.path.join(output_dir, "ablation_results.csv")
    fields = [
        "experiment", "description", "seed", "accuracy", "macro_f1",
        "roc_auc", "training_seconds", "inference_latency_ms_per_video",
        "peak_gpu_memory_mb",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result.get(field, "") for field in fields})

    grouped = {}
    for result in results:
        grouped.setdefault(result["experiment"], []).append(result)
    lines = [
        "# Ablation Study Results",
        "",
        "All runs use the same FF++ split. Values are mean +/- standard deviation across seeds.",
        "",
        "| ID | Model | Accuracy | Macro F1 | ROC-AUC | Train s | Latency ms/video | GPU MB |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for identifier, runs in grouped.items():
        def summary(field):
            values = [float(run[field]) for run in runs if field in run]
            return "n/a" if not values else f"{np.mean(values):.4f} +/- {np.std(values):.4f}"
        lines.append(
            f"| {identifier} | {runs[0]['description']} | "
            f"{summary('accuracy')} | {summary('macro_f1')} | "
            f"{summary('roc_auc')} | {summary('training_seconds')} | "
            f"{summary('inference_latency_ms_per_video')} | "
            f"{summary('peak_gpu_memory_mb')} |"
        )
    with open(os.path.join(output_dir, "ablation_results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    with open(os.path.join(output_dir, "ablation_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=_json_safe)

    try:
        import matplotlib.pyplot as plt

        identifiers = list(grouped)
        means = [
            np.mean([float(run["macro_f1"]) for run in grouped[identifier]])
            for identifier in identifiers
        ]
        deviations = [
            np.std([float(run["macro_f1"]) for run in grouped[identifier]])
            for identifier in identifiers
        ]
        figure, axis = plt.subplots(figsize=(10, 5))
        axis.bar(identifiers, means, yerr=deviations, capsize=4)
        axis.set_ylim(0, 1)
        axis.set_ylabel("Macro F1")
        axis.set_title("Ablation performance (mean +/- standard deviation)")
        figure.tight_layout()
        figure.savefig(
            os.path.join(output_dir, "ablation_macro_f1.png"),
            dpi=150,
        )
        plt.close(figure)
    except ImportError:
        print("Warning: matplotlib is unavailable; performance graph was skipped.")


def _evaluate_strongest_on_celebdf(
    results: List[Dict],
    base: Config,
    args: argparse.Namespace,
    split_csv: str,
) -> None:
    """Evaluate the two strongest completed runs on Celeb-DF-v2."""
    if not args.celebdf_path:
        return
    strongest = sorted(
        [result for result in results if os.path.isfile(result["checkpoint_path"])],
        key=lambda result: float(result.get("macro_f1", -1.0)),
        reverse=True,
    )[:2]
    cross_dir = os.path.join(args.output_dir, "cross_dataset")
    for result in strongest:
        experiment = _experiment_by_id(result["experiment"])
        config = _make_config(
            base,
            experiment,
            int(result["seed"]),
            split_csv,
            os.path.dirname(os.path.dirname(result["checkpoint_path"])),
            args,
        )
        model, processor, _ = load_checkpoint(
            result["checkpoint_path"], config.device
        )
        loader = create_cross_dataset_loader(
            "celebdf", args.celebdf_path, config, processor
        )
        if loader is None:
            raise RuntimeError("Unable to create the Celeb-DF-v2 loader.")
        metrics = evaluate(
            model,
            loader,
            config,
            save_dir=os.path.join(cross_dir, result["experiment"]),
        )
        safe_metrics = {
            key: value
            for key, value in metrics.items()
            if key not in {"all_probs", "all_labels", "all_preds"}
        }
        with open(
            os.path.join(cross_dir, f"{result['experiment']}_celebdf.json"),
            "w",
            encoding="utf-8",
        ) as output_file:
            json.dump(safe_metrics, output_file, indent=2, default=_json_safe)


def main() -> None:
    args = parse_args()
    base = Config()
    if args.dataset_path:
        base.dataset_root = args.dataset_path
    os.makedirs(args.output_dir, exist_ok=True)

    videos = discover_ffpp_videos(base.dataset_root, base.video_extensions)
    if not videos or {label for _, label in videos} != {0, 1}:
        raise ValueError("Ablations require both real and fake FF++ videos.")
    split_csv = os.path.join(args.output_dir, "shared_dataset_split.csv")
    base.split_csv_override = split_csv
    create_split_csv(videos, base)

    identifiers = args.experiments or [experiment.identifier for experiment in EXPERIMENTS]
    selected = [_experiment_by_id(identifier) for identifier in identifiers]
    results = []
    completed = {}
    for experiment in selected:
        for seed in args.seeds:
            result = _run_one(experiment, seed, base, split_csv, args, completed)
            completed[f"{experiment.identifier}_seed{seed}"] = result
            results.append(result)
            print(
                f"{experiment.identifier} seed={seed}: "
                f"accuracy={result.get('accuracy', float('nan')):.4f}, "
                f"macro_f1={result.get('macro_f1', float('nan')):.4f}"
            )
    _write_summary(results, args.output_dir)
    _evaluate_strongest_on_celebdf(results, base, args, split_csv)
    print(f"Ablation results saved under {args.output_dir}")


if __name__ == "__main__":
    main()
