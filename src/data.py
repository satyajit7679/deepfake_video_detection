"""
Video dataset, decoding, temporal sampling, augmentation, and DataLoaders.

This module handles all data-related operations for the video detection pipeline:
- Discovering video files from the FaceForensics++ dataset structure
- Assigning real/fake labels based on folder names
- Creating reproducible train/val/test splits at the source-group level
- Preventing data leakage by grouping source-related videos
- Decoding video files with OpenCV
- Uniform temporal frame sampling
- Training augmentation (random crop, flip, color jitter — consistent across frames)
- Validation/test deterministic preprocessing (center crop)
- Normalization via VideoMAEImageProcessor
"""

import os
import re
import csv
import hashlib
import cv2
import random
import warnings
import numpy as np
import torch
from collections import defaultdict
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, List, Dict
from transformers import VideoMAEImageProcessor
from sklearn.model_selection import train_test_split

from .config import Config

# ADDED: Face detection for consistent face cropping
try:
    from retinaface import RetinaFace
    RETINAFACE_AVAILABLE = True
except ImportError:
    RETINAFACE_AVAILABLE = False
    warnings.warn("RetinaFace not installed. Face cropping disabled. Install with: pip install retina-face")


# ──────────────────────────────────────────────
# FaceForensics++ folder-name → label mapping
# ──────────────────────────────────────────────

# Folder names (case-insensitive) that indicate REAL videos (label 0)
REAL_FOLDER_KEYWORDS = {
    "original",
    "original_sequences",
    "real",
}

# Folder names (case-insensitive) that indicate FAKE / manipulated videos (label 1)
FAKE_FOLDER_KEYWORDS = {
    "manipulated_sequences",
    "face2face",
    "neuraltextures",
    "faceshifter",
    "deepfakes",
    "faceswap",
    "deepfakedetection",
}


def classify_ffpp_path(relative_path: str) -> Optional[Tuple[int, str]]:
    """Classify a video directory using exact, case-insensitive path components."""
    path_parts = {part.lower() for part in Path(relative_path).parts}
    fake_matches = path_parts & FAKE_FOLDER_KEYWORDS
    real_matches = path_parts & REAL_FOLDER_KEYWORDS

    if fake_matches:
        category_matches = fake_matches - {"manipulated_sequences"}
        category = sorted(category_matches or fake_matches)[0]
        return 1, category
    if real_matches:
        return 0, "real"
    return None


# ==============================================================
# ADDED: Face Detection Utilities
# ==============================================================

def detect_face_first_frame(
    video_path: str,
    expand_ratio: float = 1.3,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Detect the primary face in the first usable frame of a video.
    
    Uses RetinaFace for robust face detection. Returns an expanded
    bounding box (x1, y1, x2, y2) or None if no face is detected.
    
    Args:
        video_path: Path to the video file.
        expand_ratio: Factor to expand the detected bounding box (1.3 = 30% larger).
    
    Returns:
        Tuple of (x1, y1, x2, y2) pixel coordinates, or None.
    """
    if not RETINAFACE_AVAILABLE:
        return None
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    bbox = None
    max_attempts = 10  # Try first 10 frames in case first frame is black
    
    for _ in range(max_attempts):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Skip nearly-black frames
        if frame.mean() < 10:
            continue
        
        try:
            # RetinaFace expects BGR (OpenCV default)
            detections = RetinaFace.detect_faces(frame)
            
            if isinstance(detections, dict) and len(detections) > 0:
                # Get the largest face (by area)
                best_face = None
                best_area = 0
                for key, face_data in detections.items():
                    facial_area = face_data.get("facial_area", [])
                    if len(facial_area) == 4:
                        x1, y1, x2, y2 = facial_area
                        area = (x2 - x1) * (y2 - y1)
                        if area > best_area:
                            best_area = area
                            best_face = facial_area
                
                if best_face is not None:
                    x1, y1, x2, y2 = best_face
                    h, w = frame.shape[:2]
                    
                    # Expand bounding box
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    bw = (x2 - x1) * expand_ratio
                    bh = (y2 - y1) * expand_ratio
                    
                    # Compute expanded box and clamp to image boundaries
                    x1 = max(0, int(cx - bw / 2))
                    y1 = max(0, int(cy - bh / 2))
                    x2 = min(w, int(cx + bw / 2))
                    y2 = min(h, int(cy + bh / 2))
                    
                    bbox = (x1, y1, x2, y2)
                    break
        except Exception:
            continue
    
    cap.release()
    return bbox


def crop_face_consistent(
    frames: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]],
    image_size: int = 224,
) -> np.ndarray:
    """
    Apply the same face bounding box crop to every frame.
    
    If bbox is None, falls back to center crop.
    
    Args:
        frames: Array of shape (N, H, W, 3).
        bbox: (x1, y1, x2, y2) from first-frame detection, or None.
        image_size: Target output size after resize.
    
    Returns:
        Cropped and resized frames of shape (N, image_size, image_size, 3).
    """
    if bbox is None:
        # Center crop fallback
        _, h, w, _ = frames.shape
        min_dim = min(h, w)
        top = (h - min_dim) // 2
        left = (w - min_dim) // 2
        frames = frames[:, top:top + min_dim, left:left + min_dim, :]
    else:
        x1, y1, x2, y2 = bbox
        # Clamp to actual frame dimensions (may differ from detection frame)
        _, h, w, _ = frames.shape
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))
        frames = frames[:, y1:y2, x1:x2, :]
    
    # Resize all frames to target size
    resized = np.stack([
        cv2.resize(f, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        for f in frames
    ])
    return resized


def resize_and_center_crop(
    frames: np.ndarray,
    image_size: int = 224,
    resize_shorter_side: int = 256,
) -> np.ndarray:
    """Apply the deterministic validation/test crop to every RGB frame."""
    _, height, width, _ = frames.shape
    if height < width:
        new_height = resize_shorter_side
        new_width = int(width * resize_shorter_side / height)
    else:
        new_width = resize_shorter_side
        new_height = int(height * resize_shorter_side / width)

    resized = np.stack([
        cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        for frame in frames
    ])
    _, new_height, new_width, _ = resized.shape
    top = (new_height - image_size) // 2
    left = (new_width - image_size) // 2
    return resized[:, top:top + image_size, left:left + image_size, :]


# ==============================================================
# 1. Dataset Inspection
# ==============================================================

def inspect_dataset(dataset_root: str, video_extensions: tuple = (".mp4", ".avi", ".mov", ".mkv", ".webm")):
    """
    Recursively inspect a dataset directory and print a summary.

    Prints:
        - Dataset root
        - Total number of video files
        - First 10 video paths
        - Parent folder names
        - File extensions found
        - Possible real/fake categories
    """
    root = Path(dataset_root)
    print(f"\n{'='*60}")
    print("Dataset Inspection")
    print(f"{'='*60}")
    print(f"  Root: {root}")
    print(f"  Exists: {root.exists()}")

    if not root.exists():
        print("  ERROR: Dataset root does not exist!")
        return

    # Collect all video files
    video_files = []
    extensions_found = set()
    parent_folders = set()

    for dirpath, dirnames, filenames in os.walk(str(root)):
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in video_extensions:
                full_path = os.path.join(dirpath, fname)
                video_files.append(full_path)
                extensions_found.add(ext)
                # Collect relative parent path from root
                rel = os.path.relpath(dirpath, str(root))
                parent_folders.add(rel)

    print(f"\n  Total video files: {len(video_files)}")
    print(f"  Extensions found: {sorted(extensions_found)}")

    print(f"\n  Parent folders ({len(parent_folders)}):")
    for pf in sorted(parent_folders)[:30]:
        count = sum(1 for v in video_files if os.path.relpath(os.path.dirname(v), str(root)) == pf)
        print(f"    {pf}  ({count} videos)")
    if len(parent_folders) > 30:
        print(f"    ... and {len(parent_folders) - 30} more")

    print(f"\n  First 10 video paths:")
    for vp in sorted(video_files)[:10]:
        print(f"    {vp}")

    # Try to identify real/fake categories
    print(f"\n  Category detection:")
    for pf in sorted(parent_folders):
        classification = classify_ffpp_path(pf)
        if classification is None:
            category = "UNKNOWN"
        elif classification[0] == 0:
            category = "REAL"
        else:
            category = "FAKE"
        count = sum(1 for v in video_files if os.path.relpath(os.path.dirname(v), str(root)) == pf)
        if count > 0:
            print(f"    {pf}: {category} ({count} videos)")

    print(f"{'='*60}\n")


# ==============================================================
# 2. Video Discovery & Labeling
# ==============================================================

def discover_ffpp_videos(
    dataset_root: str,
    video_extensions: tuple = (".mp4", ".avi", ".mov", ".mkv", ".webm"),
) -> List[Tuple[str, int]]:
    """
    Walk the FaceForensics++ directory and discover videos with real/fake labels.

    Labeling rules:
        - label 0 = real (folders matching REAL_FOLDER_KEYWORDS)
        - label 1 = fake (folders matching FAKE_FOLDER_KEYWORDS)
        - Videos in ambiguous or unrecognized folders are excluded with a warning

    The function handles multiple known FF++ layouts:
        - Standard: original_sequences/youtube/c23/videos/ and manipulated_sequences/*/c23/videos/
        - Flat: real/ and fake/ subdirectories
        - Any recursive structure with recognizable folder names

    Args:
        dataset_root: Root directory of the FaceForensics++ dataset.
        video_extensions: Tuple of video file extensions to include.

    Returns:
        List of (video_path, label) tuples.
    """
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    videos = []
    excluded_count = 0
    excluded_folders = set()

    for dirpath, dirnames, filenames in os.walk(str(root)):
        video_files_in_dir = [
            f for f in filenames
            if os.path.splitext(f)[1].lower() in video_extensions
        ]
        if not video_files_in_dir:
            continue

        # Determine label from exact directory path components. Fake categories
        # take precedence because manipulated_sequences may contain real-like names.
        rel_path = os.path.relpath(dirpath, str(root))
        classification = classify_ffpp_path(rel_path)
        if classification is None:
            # Unrecognized folder — exclude
            excluded_count += len(video_files_in_dir)
            excluded_folders.add(rel_path)
            continue
        label = classification[0]

        for fname in sorted(video_files_in_dir):
            videos.append((os.path.join(dirpath, fname), label))

    # Report
    real_count = sum(1 for _, l in videos if l == 0)
    fake_count = sum(1 for _, l in videos if l == 1)
    fake_counts = defaultdict(int)
    for dirpath, _, filenames in os.walk(str(root)):
        video_files_in_dir = [
            f for f in filenames
            if os.path.splitext(f)[1].lower() in video_extensions
        ]
        classification = classify_ffpp_path(os.path.relpath(dirpath, str(root)))
        if classification is not None and classification[0] == 1:
            fake_counts[classification[1]] += len(video_files_in_dir)

    print(f"\n{'='*60}")
    print("FaceForensics++ Video Discovery")
    print(f"{'='*60}")
    print(f"  Dataset root: {root}")
    print(f"  Total videos found: {len(videos)}")
    print(f"  Real videos (label 0): {real_count}")
    print(f"  Fake videos (label 1): {fake_count}")
    for category, count in sorted(fake_counts.items()):
        print(f"    {category}: {count}")

    if excluded_count > 0:
        print(f"\n  WARNING: {excluded_count} videos excluded (unrecognized folders):")
        for ef in sorted(excluded_folders):
            print(f"    - {ef}")

    # Example paths
    real_examples = [p for p, l in videos if l == 0][:3]
    fake_examples = [p for p, l in videos if l == 1][:3]
    if real_examples:
        print(f"\n  Example real paths:")
        for rp in real_examples:
            print(f"    {rp}")
    if fake_examples:
        print(f"\n  Example fake paths:")
        for fp in fake_examples:
            print(f"    {fp}")

    print(f"{'='*60}\n")

    return videos


# ==============================================================
# 3. Source-Video Grouping & Stratified Splitting
# ==============================================================

SPLIT_GROUPING_RULE = "ffpp_source_v2"


def _extract_source_ids(video_path: str) -> frozenset:
    """
    Extract the original source identity from an FF++ video filename.

    Standard FF++ names are ``000.mp4`` for an original and
    ``000_003.mp4`` for a manipulation of original ``000``. The second
    component is the target/manipulation identity, not another source.
    Non-canonical names receive a unique identity and are never merged by
    incidental numeric components.

    Returns:
        A one-element frozenset containing the source identity.
    """
    basename = os.path.splitext(os.path.basename(video_path))[0]
    original_match = re.fullmatch(r"(\d{3})", basename)
    manipulated_match = re.fullmatch(r"(\d{3})_(\d{3})", basename)
    if original_match:
        return frozenset({original_match.group(1)})
    if manipulated_match:
        return frozenset({manipulated_match.group(1)})

    normalized_path = os.path.normcase(os.path.abspath(video_path))
    return frozenset({f"path:{normalized_path}"})


def _build_source_groups(
    videos: List[Tuple[str, int]],
) -> Dict[str, List[int]]:
    """Map each validated source identity to all related video indices."""
    groups: Dict[str, List[int]] = defaultdict(list)
    for index, (path, _) in enumerate(videos):
        source_ids = _extract_source_ids(path)
        if len(source_ids) != 1:
            raise ValueError(f"Expected one source identity for video: {path}")
        groups[next(iter(source_ids))].append(index)
    return dict(groups)


def _dataset_manifest(videos: List[Tuple[str, int]]) -> str:
    """Return a stable digest for the exact paths and labels being split."""
    manifest = "\n".join(
        f"{os.path.normcase(os.path.abspath(path))}\t{label}"
        for path, label in sorted(videos)
    )
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def _write_leakage_audit(
    csv_path: str,
    source_to_splits: Dict[str, set],
) -> None:
    """Write a report of source identities occurring in multiple splits."""
    overlaps = {
        source_id: sorted(splits)
        for source_id, splits in source_to_splits.items()
        if len(splits) > 1
    }

    audit_path = os.path.splitext(csv_path)[0] + "_leakage_audit.txt"
    with open(audit_path, "w", encoding="utf-8") as audit:
        audit.write("FaceForensics++ split leakage audit\n")
        audit.write(f"Grouping rule: {SPLIT_GROUPING_RULE}\n")
        audit.write(f"Overlapping source IDs: {len(overlaps)}\n")
        if overlaps:
            for source_id, splits in sorted(overlaps.items()):
                audit.write(f"{source_id}: {', '.join(splits)}\n")
        else:
            audit.write("No source identities overlap between splits.\n")

    if overlaps:
        raise RuntimeError(
            f"Source leakage detected; see audit report: {audit_path}"
        )
    print(f"  Leakage audit saved: {audit_path}")


def create_split_csv(
    videos: List[Tuple[str, int]],
    config: Config,
) -> str:
    """
    Create or load a train/val/test split CSV for the discovered videos.

    Splitting strategy:
        - Split at the source-group level (not the video level)
        - Group each original with its manipulations using the FF++ naming rule
        - Stratify by group composition (real, fake, or mixed)
        - Fixed random seed for reproducibility

    If the CSV already exists, it is reused to maintain consistency
    between training runs.

    Args:
        videos: List of (video_path, label) tuples.
        config: Project configuration.

    Returns:
        Path to the split CSV file.
    """
    csv_path = config.split_csv_path
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    manifest = _dataset_manifest(videos)

    # Check if split CSV already exists and matches the complete current input.
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        required_columns = {
            "video_path", "label", "split", "source_id", "split_seed",
            "grouping_rule", "dataset_manifest",
        }
        existing_manifest = rows[0].get("dataset_manifest") if rows else None
        existing_paths = {
            (row.get("video_path"), int(row.get("label", -1)))
            for row in rows
        }
        current_paths = set(videos)
        row_metadata_matches = all(
            row.get("split_seed") == str(config.seed)
            and row.get("grouping_rule") == SPLIT_GROUPING_RULE
            and row.get("dataset_manifest") == manifest
            and row.get("source_id") == next(
                iter(_extract_source_ids(row["video_path"]))
            )
            for row in rows
        )
        metadata_matches = (
            rows
            and required_columns.issubset(rows[0])
            and existing_manifest == manifest
            and row_metadata_matches
            and existing_paths == current_paths
        )
        if metadata_matches:
            print(f"Reusing existing split CSV: {csv_path}")
            _print_split_summary(csv_path)
            source_to_splits: Dict[str, set] = defaultdict(set)
            for row in rows:
                source_to_splits[row["source_id"]].add(row["split"])
            _write_leakage_audit(csv_path, source_to_splits)
            return csv_path
        print("  Existing split does not match the current manifest or grouping rules.")
        print("  Regenerating split.")

    print("Creating new dataset split...")

    # ── Step 1: Build source groups and preserve mixed composition ──
    groups = _build_source_groups(videos)
    group_list = []
    for source_id, indices in groups.items():
        labels = {videos[i][1] for i in indices}
        composition = "mixed" if labels == {0, 1} else (
            "fake" if labels == {1} else "real"
        )
        group_list.append((source_id, indices, composition))

    # ── Step 3: Stratified split at the GROUP level ──
    group_keys = [group[0] for group in group_list]
    group_compositions = [group[2] for group in group_list]

    val_test_ratio = config.val_ratio + config.test_ratio
    try:
        train_keys, temp_keys, train_compositions, temp_compositions = (
            train_test_split(
                group_keys,
                group_compositions,
                test_size=val_test_ratio,
                stratify=group_compositions,
                random_state=config.seed,
            )
        )
        relative_test = config.test_ratio / val_test_ratio
        val_keys, test_keys, _, _ = train_test_split(
            temp_keys,
            temp_compositions,
            test_size=relative_test,
            stratify=temp_compositions,
            random_state=config.seed,
        )
    except ValueError as exc:
        raise ValueError(
            "Unable to create class-representative group splits. "
            "Add more distinct source identities or adjust split ratios."
        ) from exc

    train_keys_set = set(train_keys)
    val_keys_set = set(val_keys)
    test_keys_set = set(test_keys)

    # ── Step 4: Assign split to each video ──
    key_to_group = {group[0]: group for group in group_list}
    video_splits = [None] * len(videos)

    for gkey in train_keys_set:
        for idx in key_to_group[gkey][1]:
            video_splits[idx] = "train"
    for gkey in val_keys_set:
        for idx in key_to_group[gkey][1]:
            video_splits[idx] = "validation"
    for gkey in test_keys_set:
        for idx in key_to_group[gkey][1]:
            video_splits[idx] = "test"

    source_to_splits: Dict[str, set] = defaultdict(set)
    for source_id in train_keys_set:
        source_to_splits[source_id].add("train")
    for source_id in val_keys_set:
        source_to_splits[source_id].add("validation")
    for source_id in test_keys_set:
        source_to_splits[source_id].add("test")

    split_labels = defaultdict(set)
    for index, (_, label) in enumerate(videos):
        split_labels[video_splits[index]].add(label)
    missing_class_splits = [
        split for split in ("train", "validation", "test")
        if split_labels[split] != {0, 1}
    ]
    if missing_class_splits:
        raise ValueError(
            "Group-aware split cannot represent both classes in: "
            + ", ".join(missing_class_splits)
        )

    # ── Step 5: Write CSV ──
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "video_path", "label", "split", "source_id", "split_seed",
            "grouping_rule", "dataset_manifest",
        ])
        for i, (path, label) in enumerate(videos):
            source_id = next(iter(_extract_source_ids(path)))
            writer.writerow([
                path, label, video_splits[i], source_id, config.seed,
                SPLIT_GROUPING_RULE, manifest,
            ])

    print(f"  Split CSV saved: {csv_path}")
    _print_split_summary(csv_path)
    _write_leakage_audit(csv_path, source_to_splits)

    return csv_path


def _print_split_summary(csv_path: str):
    """Print a summary of the dataset split from the CSV."""
    split_counts = defaultdict(lambda: {"real": 0, "fake": 0, "total": 0})

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row["split"]
            label = int(row["label"])
            split_counts[split]["total"] += 1
            if label == 0:
                split_counts[split]["real"] += 1
            else:
                split_counts[split]["fake"] += 1

    print(f"\n  Split summary:")
    for split_name in ["train", "validation", "test"]:
        c = split_counts[split_name]
        print(f"    {split_name:12s}: {c['total']:5d} videos "
              f"(real={c['real']}, fake={c['fake']})")

    total = sum(c["total"] for c in split_counts.values())
    print(f"    {'total':12s}: {total:5d} videos")

    # Check for duplicates
    all_paths = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_paths.append(row["video_path"])

    if len(all_paths) != len(set(all_paths)):
        print("  WARNING: Duplicate video paths detected across splits!")
    else:
        print("  ✓ No duplicate videos across splits.")


def load_split_csv(csv_path: str, split: str) -> List[Tuple[str, int]]:
    """
    Load video paths and labels for a specific split from the CSV.

    Args:
        csv_path: Path to the dataset_split.csv file.
        split: One of 'train', 'validation', 'test'.

    Returns:
        List of (video_path, label) tuples.
    """
    videos = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["split"] == split:
                videos.append((row["video_path"], int(row["label"])))
    return videos


# ==============================================================
# 4. Video Dataset (path-list based)
# ==============================================================

class FFPPVideoDataset(Dataset):
    """
    PyTorch Dataset for FaceForensics++ videos.

    Unlike the folder-scanning VideoDataset, this class receives an
    explicit list of (video_path, label) tuples, allowing CSV-based
    split management without copying files.

    Each video is decoded, temporally sampled to `num_frames` frames,
    spatially preprocessed, and normalized for VideoMAE input.
    """

    def __init__(
        self,
        samples: List[Tuple[str, int]],
        config: Config,
        processor: VideoMAEImageProcessor,
        is_training: bool = False,
        use_face_cropping: bool = False,  # ADDED
        face_expand_ratio: float = 1.3,  # ADDED
    ):
        """
        Args:
            samples: List of (video_path, label) tuples.
            config: Project configuration.
            processor: VideoMAEImageProcessor for normalization.
            is_training: If True, apply random augmentation.
            use_face_cropping: If True, detect and crop faces consistently.  # ADDED
            face_expand_ratio: Factor to expand detected face bounding box.  # ADDED
        """
        self.samples = samples
        self.config = config
        self.processor = processor
        self.is_training = is_training
        self.num_frames = config.num_frames
        self.image_size = config.image_size
        self.use_face_cropping = use_face_cropping  # ADDED
        self.face_expand_ratio = face_expand_ratio  # ADDED
        self._face_bbox_cache: Dict[str, Optional[Tuple[int, int, int, int]]] = {}  # ADDED

    def __len__(self) -> int:
        return len(self.samples)

    # ADDED: Face detection method with caching
    def _get_face_bbox(self, video_path: str) -> Optional[Tuple[int, int, int, int]]:
        """Get cached face bbox or detect from first frame."""
        if video_path not in self._face_bbox_cache:
            self._face_bbox_cache[video_path] = detect_face_first_frame(
                video_path, self.face_expand_ratio
            )
        return self._face_bbox_cache[video_path]

    def __getitem__(self, idx: int) -> Optional[Dict]:
        """
        Load and preprocess a video.

        Returns:
            Dictionary with 'pixel_values' tensor and 'label' tensor,
            or None if the video is corrupted (handled by collate_fn).
        """
        video_path, label = self.samples[idx]

        try:
            if self.config.temporal_model_enabled:
                segment_frames = self._decode_temporal_segments(video_path)
            else:
                segment_frames = [self._decode_and_sample(video_path)]
        except Exception as e:
            warnings.warn(f"Failed to decode video {video_path}: {e}")
            return None

        if not segment_frames or any(
            frames is None or len(frames) == 0 for frames in segment_frames
        ):
            warnings.warn(f"No frames extracted from {video_path}")
            return None

        face_bbox = None
        if self.use_face_cropping:
            face_bbox = self._get_face_bbox(video_path)

        processed_segments = []
        for frames in segment_frames:
            frames = self._spatial_transform(frames, face_bbox=face_bbox)
            inputs = self.processor(list(frames), return_tensors="pt")
            processed_segments.append(inputs["pixel_values"].squeeze(0))
        pixel_values = torch.stack(processed_segments)
        if not self.config.temporal_model_enabled:
            pixel_values = pixel_values.squeeze(0)

        return {
            "pixel_values": pixel_values,
            "label": torch.tensor(label, dtype=torch.long),
        }

    def _decode_temporal_segments(self, video_path: str) -> List[np.ndarray]:
        """Decode real consecutive segments for temporal feature learning."""
        frames = self._decode_all_frames(video_path)
        if frames is None or len(frames) == 0:
            return []
        total = len(frames)
        segments = []
        for segment_index in range(self.config.temporal_segments):
            start = (segment_index * total) // self.config.temporal_segments
            end = ((segment_index + 1) * total) // self.config.temporal_segments
            segment = frames[start:max(end, start + 1)]
            segments.append(self._sample_frame_array(segment))
        return segments

    def _decode_all_frames(self, video_path: str) -> Optional[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        frames = []
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        return np.array(frames) if frames else None

    def _sample_frame_array(self, frames: np.ndarray) -> np.ndarray:
        """Sample exactly num_frames from a segment, looping short segments."""
        total = len(frames)
        if total == 0:
            return frames
        if total < self.num_frames:
            indices = list(range(total))
            while len(indices) < self.num_frames:
                indices.extend(range(total))
            return frames[indices[:self.num_frames]]
        if total == self.num_frames:
            return frames
        if self.is_training:
            tick = total / self.num_frames
            indices = [
                min(int(tick * i + random.uniform(0, tick)), total - 1)
                for i in range(self.num_frames)
            ]
        else:
            indices = np.linspace(
                0, total - 1, self.num_frames, dtype=int
            ).tolist()
        return frames[indices]

    def _decode_and_sample(self, video_path: str) -> Optional[np.ndarray]:
        """
        Decode only the needed frames from a video file.

        Instead of loading ALL frames into memory (which can be hundreds of MB),
        this method:
        1. Gets the total frame count via OpenCV metadata
        2. Computes which frame indices to sample
        3. Seeks to and decodes only those frames

        Returns:
            numpy array of shape (num_frames, H, W, 3) in RGB, or None.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Fallback: if metadata is missing, count frames manually
        if total_frames <= 0:
            total_frames = 0
            while True:
                ret, _ = cap.read()
                if not ret:
                    break
                total_frames += 1
            cap.release()
            if total_frames == 0:
                return None
            # Reopen for actual reading
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None

        target = self.num_frames

        # Compute frame indices to sample
        if total_frames <= 0:
            cap.release()
            return None
        elif total_frames < target:
            # Loop frames to reach the target count
            base_indices = list(range(total_frames))
            indices = base_indices.copy()
            while len(indices) < target:
                indices.extend(base_indices)
            indices = sorted(indices[:target])
        elif total_frames == target:
            indices = list(range(total_frames))
        else:
            if self.is_training:
                # Slightly randomized uniform sampling for training
                tick = total_frames / target
                indices = [
                    int(tick * i + random.uniform(0, tick)) for i in range(target)
                ]
                indices = [min(idx, total_frames - 1) for idx in indices]
            else:
                # Deterministic uniform sampling for val/test
                indices = np.linspace(0, total_frames - 1, target, dtype=int).tolist()

        # Decode only the selected frames
        frames = []
        indices_set = set(indices)
        # For efficiency, read sequentially and only keep frames at selected indices
        # This avoids costly random seeks which can be slow on some codecs
        max_idx = max(indices)
        for frame_idx in range(max_idx + 1):
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx in indices_set:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)

        cap.release()

        if len(frames) == 0:
            return None

        # If we got fewer frames than expected (e.g., file truncated), loop to fill
        while len(frames) < target:
            frames.append(frames[-1])
        frames = frames[:target]

        # Reorder to match the original index order (important for looped frames)
        # Since we read sequentially and indices is sorted, the order is correct
        return np.array(frames)

    def _spatial_transform(self, frames: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:  # MODIFIED: accept face_bbox
        """
        Apply spatial transformations to all frames consistently.

        Training: random resized crop + horizontal flip + mild color jitter.
        Validation/Test: resize + center crop.
        
        If face cropping is enabled, uses the detected face bounding box
        instead of random/center crop.
        """
        # ADDED: Face cropping path
        if self.use_face_cropping and RETINAFACE_AVAILABLE:
            # Apply consistent face crop (already resizes to image_size)
            frames = crop_face_consistent(frames, face_bbox, self.image_size)
            if self.is_training:
                # Still apply augmentations on the cropped face region
                frames = self._random_horizontal_flip(frames, p=0.5)
                frames = self._color_jitter(
                    frames,
                    brightness=self.config.augmentation_brightness,
                    contrast=self.config.augmentation_contrast,
                    saturation=self.config.augmentation_saturation,
                )
            return frames

        # EXISTING: Original behavior when face cropping is not used
        if self.is_training:
            frames = self._random_resized_crop(frames, self.image_size)
            frames = self._random_horizontal_flip(frames, p=0.5)
            frames = self._color_jitter(
                frames,
                brightness=self.config.augmentation_brightness,
                contrast=self.config.augmentation_contrast,
                saturation=self.config.augmentation_saturation,
            )
        else:
            frames = resize_and_center_crop(
                frames,
                self.image_size,
                self.config.resize_shorter_side,
            )

        return frames

    def _random_resized_crop(
        self, frames: np.ndarray, target_size: int
    ) -> np.ndarray:
        """Random resized crop applied consistently to all frames."""
        _, h, w, _ = frames.shape

        # Random scale between 0.7 and 1.0 of the shorter side
        min_dim = min(h, w)
        scale = random.uniform(
            self.config.augmentation_scale_min,
            self.config.augmentation_scale_max,
        )
        crop_size = int(min_dim * scale)

        # Random crop position
        top = random.randint(0, h - crop_size)
        left = random.randint(0, w - crop_size)

        # Apply same crop to all frames
        frames = frames[:, top:top + crop_size, left:left + crop_size, :]

        # Resize to target
        resized = np.stack([
            cv2.resize(f, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
            for f in frames
        ])
        return resized

    def _resize_and_center_crop(
        self, frames: np.ndarray, target_size: int
    ) -> np.ndarray:
        """Resize shorter side to target_size, then center crop."""
        _, h, w, _ = frames.shape

        # Resize so shorter side = target_size + margin for crop
        return resize_and_center_crop(
            frames,
            target_size,
            self.config.resize_shorter_side,
        )

    def _random_horizontal_flip(
        self, frames: np.ndarray, p: float = 0.5
    ) -> np.ndarray:
        """Flip all frames horizontally with probability p."""
        if random.random() < p:
            frames = frames[:, :, ::-1, :].copy()
        return frames

    def _color_jitter(
        self,
        frames: np.ndarray,
        brightness: float = 0.1,
        contrast: float = 0.1,
        saturation: float = 0.1,
    ) -> np.ndarray:
        """
        Apply mild color jitter consistently across all frames.

        Same jitter parameters are used for every frame in the clip
        to maintain temporal consistency.
        """
        # Random brightness
        b_factor = 1.0 + random.uniform(-brightness, brightness)
        frames = np.clip(frames * b_factor, 0, 255).astype(np.uint8)

        # Random contrast
        c_factor = 1.0 + random.uniform(-contrast, contrast)
        mean = frames.mean(axis=(1, 2, 3), keepdims=True)
        frames = np.clip((frames - mean) * c_factor + mean, 0, 255).astype(np.uint8)

        # Random saturation
        s_factor = 1.0 + random.uniform(-saturation, saturation)
        gray = np.mean(frames, axis=-1, keepdims=True)
        frames = np.clip(gray + (frames - gray) * s_factor, 0, 255).astype(np.uint8)

        return frames


# ==============================================================
# 5. Collate & DataLoader creation (FF++ pipeline)
# ==============================================================

def collate_fn(batch):
    """
    Custom collate function that filters out None samples (corrupted videos).
    """
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "labels": torch.stack([item["label"] for item in batch]),
    }


def _require_valid_sample(dataset: FFPPVideoDataset, name: str) -> None:
    """Fail early when a dataset contains no decodable samples."""
    for index in range(len(dataset)):
        if dataset[index] is not None:
            return
    raise ValueError(f"{name} dataset contains no valid, decodable videos.")


def create_ffpp_dataloaders(
    csv_path: str,
    config: Config,
    processor: VideoMAEImageProcessor,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create training, validation, and test DataLoaders from the split CSV.

    Args:
        csv_path: Path to the dataset_split.csv file.
        config: Project configuration.
        processor: VideoMAEImageProcessor for normalization.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    train_samples = load_split_csv(csv_path, "train")
    val_samples = load_split_csv(csv_path, "validation")
    test_samples = load_split_csv(csv_path, "test")

    # Cap the number of videos per split if limits are set
    if config.max_train_videos is not None and len(train_samples) > config.max_train_videos:
        random.seed(config.seed)  # deterministic subsample
        train_samples = random.sample(train_samples, config.max_train_videos)
        print(f"  Capped training videos to {config.max_train_videos} "
              f"(from {len(load_split_csv(csv_path, 'train'))})")

    if config.max_val_videos is not None and len(val_samples) > config.max_val_videos:
        random.seed(config.seed)
        val_samples = random.sample(val_samples, config.max_val_videos)
        print(f"  Capped validation videos to {config.max_val_videos} "
              f"(from {len(load_split_csv(csv_path, 'validation'))})")

    train_dataset = FFPPVideoDataset(
        samples=train_samples,
        config=config,
        processor=processor,
        is_training=True,
        use_face_cropping=config.use_face_cropping,  # ADDED
        face_expand_ratio=config.face_expand_ratio,  # ADDED
    )
    val_dataset = FFPPVideoDataset(
        samples=val_samples,
        config=config,
        processor=processor,
        is_training=False,
        use_face_cropping=config.use_face_cropping,  # ADDED
        face_expand_ratio=config.face_expand_ratio,  # ADDED
    )
    test_dataset = FFPPVideoDataset(
        samples=test_samples,
        config=config,
        processor=processor,
        is_training=False,
        use_face_cropping=config.use_face_cropping,  # ADDED
        face_expand_ratio=config.face_expand_ratio,  # ADDED
    )

    print(f"Dataset sizes — Train: {len(train_dataset)}, "
          f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty; no valid samples are available.")
    if len(val_dataset) == 0:
        raise ValueError("Validation dataset is empty; no valid samples are available.")
    _require_valid_sample(train_dataset, "Training")
    _require_valid_sample(val_dataset, "Validation")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=config.device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=config.device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=config.device.type == "cuda",
    )

    if len(train_loader) == 0:
        raise ValueError("Training DataLoader is empty.")
    if len(val_loader) == 0:
        raise ValueError("Validation DataLoader is empty.")

    return train_loader, val_loader, test_loader


# ==============================================================
# 6. Test utility — load single videos
# ==============================================================

def test_load_single_videos(
    videos: List[Tuple[str, int]],
    config: Config,
    processor: VideoMAEImageProcessor,
):
    """
    Load one real and one fake video and print diagnostic info.

    Prints:
        - Tensor shape
        - Label
        - Min/max pixel values
    """
    real_video = next((v for v in videos if v[1] == 0), None)
    fake_video = next((v for v in videos if v[1] == 1), None)

    test_ds = FFPPVideoDataset(
        samples=[v for v in [real_video, fake_video] if v is not None],
        config=config,
        processor=processor,
        is_training=False,
    )

    print(f"\n{'='*60}")
    print("Single Video Load Test")
    print(f"{'='*60}")

    for i, (path, expected_label) in enumerate(test_ds.samples):
        item = test_ds[i]
        if item is None:
            print(f"  [{i}] FAILED to load: {path}")
            continue

        pv = item["pixel_values"]
        lbl = item["label"].item()
        label_name = "real" if lbl == 0 else "fake"

        print(f"  [{i}] {label_name} video:")
        print(f"       Path:        {path}")
        print(f"       Tensor shape: {pv.shape}")
        print(f"       Label:        {lbl} ({label_name})")
        print(f"       Min pixel:    {pv.min().item():.4f}")
        print(f"       Max pixel:    {pv.max().item():.4f}")

    print(f"{'='*60}\n")


# ==============================================================
# Cross-Dataset Evaluation Loaders
# ==============================================================

# Dataset-specific directory structure handlers
CROSS_DATASET_CONFIGS = {
    "celebdf": {
        "real_dirs": ["Celeb-real", "YouTube-real"],
        "fake_dirs": ["Celeb-synthesis"],
    },
    "dfdc": {
        # DFDC has numbered part folders with metadata.json
        "structure": "dfdc",
    },
    "genvidbench": {
        "real_dirs": ["real"],
        "fake_dirs": ["fake", "generated"],
    },
}


def discover_cross_dataset_videos(
    dataset_root: str,
    dataset_name: str,
    video_extensions: tuple = (".mp4", ".avi", ".mov", ".mkv", ".webm"),
) -> List[Tuple[str, int]]:
    """
    Discover videos from external evaluation datasets.
    
    Supports:
    - Celeb-DF-v2: Celeb-real/, YouTube-real/ (label 0), Celeb-synthesis/ (label 1)
    - DFDC: Reads from metadata.json in each part folder
    - GenVidBench: real/ (label 0), fake/ or generated/ (label 1)
    - Generic: Any dataset with 'real' and 'fake' subdirectories
    
    Args:
        dataset_root: Root directory of the external dataset.
        dataset_name: One of 'celebdf', 'dfdc', 'genvidbench', or 'generic'.
        video_extensions: Video file extensions to include.
    
    Returns:
        List of (video_path, label) tuples.
    """
    root = Path(dataset_root)
    if not root.exists():
        warnings.warn(f"Cross-dataset root does not exist: {root}")
        return []
    
    videos = []
    
    if dataset_name == "celebdf":
        return discover_celebdf_v2_videos(dataset_root, video_extensions)
    
    elif dataset_name == "dfdc":
        import json as json_module
        # DFDC has part_XX folders, each with metadata.json
        for part_dir in sorted(root.iterdir()):
            if not part_dir.is_dir():
                continue
            meta_path = part_dir / "metadata.json"
            if meta_path.exists():
                try:
                    with open(meta_path, "r") as f:
                        metadata = json_module.load(f)
                    for fname, info in metadata.items():
                        video_path = part_dir / fname
                        if video_path.exists() and video_path.suffix.lower() in video_extensions:
                            label = 1 if info.get("label", "").upper() == "FAKE" else 0
                            videos.append((str(video_path), label))
                except Exception as e:
                    warnings.warn(f"Failed to parse DFDC metadata in {part_dir}: {e}")
            else:
                # Fallback: try folder name heuristics
                for f in sorted(part_dir.rglob("*")):
                    if f.suffix.lower() in video_extensions:
                        # Without metadata, we can't determine labels
                        warnings.warn(f"DFDC part {part_dir.name} has no metadata.json. Skipping.")
                        break
    
    elif dataset_name == "genvidbench":
        for subdir in sorted(root.iterdir()):
            if not subdir.is_dir():
                continue
            name_lower = subdir.name.lower()
            if name_lower in ("real",):
                label = 0
            elif name_lower in ("fake", "generated", "synthetic"):
                label = 1
            else:
                continue
            for f in sorted(subdir.rglob("*")):
                if f.suffix.lower() in video_extensions:
                    videos.append((str(f), label))
    
    else:
        # Generic: look for real/ and fake/ subdirectories
        for subdir in sorted(root.iterdir()):
            if not subdir.is_dir():
                continue
            name_lower = subdir.name.lower()
            if name_lower in ("real", "original", "authentic"):
                label = 0
            elif name_lower in ("fake", "manipulated", "synthetic", "generated"):
                label = 1
            else:
                continue
            for f in sorted(subdir.rglob("*")):
                if f.suffix.lower() in video_extensions:
                    videos.append((str(f), label))
    
    real_count = sum(1 for _, l in videos if l == 0)
    fake_count = sum(1 for _, l in videos if l == 1)
    print(f"\n  Cross-dataset '{dataset_name}': {len(videos)} videos "
          f"(real={real_count}, fake={fake_count})")
    
    return videos


def discover_celebdf_v2_videos(
    dataset_root: str,
    video_extensions: tuple = (".mp4", ".avi", ".mov", ".mkv", ".webm"),
) -> List[Tuple[str, int]]:
    """Discover Celeb-DF-v2 videos using its official directory names.

    Celeb-DF-v2 distributes genuine videos under ``Celeb-real`` and
    ``YouTube-real`` and synthesized videos under ``Celeb-synthesis``.
    Directory matching is case-insensitive, but labels are assigned only from
    these exact directory names.
    """
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Celeb-DF-v2 root does not exist: {root}")

    directory_names = {
        "celeb-real": 0,
        "youtube-real": 0,
        "celeb-synthesis": 1,
    }
    matched = {}
    for candidate in [root, *root.rglob("*")]:
        if not candidate.is_dir():
            continue
        label = directory_names.get(candidate.name.lower())
        if label is not None:
            matched.setdefault(candidate.resolve(), label)

    if not matched:
        raise ValueError(
            "Celeb-DF-v2 directories were not found. Expected "
            "Celeb-real, YouTube-real, and/or Celeb-synthesis."
        )

    videos: List[Tuple[str, int]] = []
    for directory, label in sorted(matched.items(), key=lambda item: str(item[0])):
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in video_extensions:
                videos.append((str(path), label))

    if not videos:
        raise ValueError(f"No supported videos found under Celeb-DF-v2 root: {root}")

    real_count = sum(label == 0 for _, label in videos)
    fake_count = sum(label == 1 for _, label in videos)
    if real_count == 0 or fake_count == 0:
        raise ValueError(
            f"Celeb-DF-v2 must contain both classes; found real={real_count}, "
            f"fake={fake_count}."
        )

    print(
        f"\nCeleb-DF-v2 discovery\n"
        f"  Root: {root}\n"
        f"  Genuine videos: {real_count}\n"
        f"  Synthesized videos: {fake_count}"
    )
    return videos


def validate_video_decoding(
    videos: List[Tuple[str, int]],
) -> Dict[str, float]:
    """Check path validity and first-frame decoding for every video."""
    missing = 0
    decoded = 0
    for path, _ in videos:
        if not os.path.isfile(path):
            missing += 1
            continue
        capture = cv2.VideoCapture(path)
        opened = capture.isOpened()
        success, _ = capture.read() if opened else (False, None)
        capture.release()
        if opened and success:
            decoded += 1

    total = len(videos)
    decode_rate = decoded / total if total else 0.0
    report = {
        "total_videos": total,
        "decoded_videos": decoded,
        "missing_paths": missing,
        "decode_success_rate": decode_rate,
    }
    print(
        f"  Decoding check: {decoded}/{total} videos readable "
        f"({decode_rate:.2%})"
    )
    if missing or decoded != total:
        raise ValueError(
            "Celeb-DF-v2 contains missing or undecodable videos; "
            f"missing={missing}, undecodable={total - missing - decoded}."
        )
    return report


def create_cross_dataset_loader(
    dataset_name: str,
    dataset_root: str,
    config: Config,
    processor: VideoMAEImageProcessor,
    max_videos: Optional[int] = None,
) -> Optional[DataLoader]:
    """
    Create a DataLoader for an external evaluation dataset.
    
    Args:
        dataset_name: Name of the dataset ('celebdf', 'dfdc', 'genvidbench').
        dataset_root: Root directory of the dataset.
        config: Project configuration.
        processor: VideoMAEImageProcessor.
        max_videos: Optional cap on number of videos.
    
    Returns:
        DataLoader or None if dataset not found.
    """
    if not dataset_root or not os.path.isdir(dataset_root):
        print(f"  Cross-dataset '{dataset_name}' root not found: {dataset_root}")
        return None
    
    if dataset_name == "celebdf":
        videos = discover_celebdf_v2_videos(
            dataset_root, config.video_extensions
        )
        validate_video_decoding(videos)
    else:
        videos = discover_cross_dataset_videos(
            dataset_root, dataset_name, config.video_extensions
        )
    
    if len(videos) == 0:
        print(f"  No videos found for cross-dataset '{dataset_name}'")
        return None
    
    if max_videos is not None and len(videos) > max_videos:
        random.seed(config.seed)
        videos = random.sample(videos, max_videos)
        print(f"  Capped to {max_videos} videos")
    
    dataset = FFPPVideoDataset(
        samples=videos,
        config=config,
        processor=processor,
        is_training=False,
        use_face_cropping=config.use_face_cropping,  # ADDED
        face_expand_ratio=config.face_expand_ratio,  # ADDED
    )
    
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=config.device.type == "cuda",
    )
    
    return loader


# ==============================================================
# 7. Legacy folder-scanning dataset (kept for backward compat)
# ==============================================================

class VideoDataset(Dataset):
    """
    PyTorch Dataset for loading video files organized in class folders.

    Expected structure:
        root_dir/
            fake/
                video_001.mp4
                video_002.mp4
            real/
                video_001.mp4
                video_002.mp4

    Each video is decoded, temporally sampled to `num_frames` frames,
    spatially preprocessed, and normalized for VideoMAE input.
    """

    def __init__(
        self,
        root_dir: str,
        config: Config,
        processor: VideoMAEImageProcessor,
        is_training: bool = False,
    ):
        """
        Args:
            root_dir: Path to split directory (e.g., video_dataset/train).
            config: Project configuration.
            processor: VideoMAEImageProcessor for normalization.
            is_training: If True, apply random augmentation.
        """
        self.root_dir = root_dir
        self.config = config
        self.processor = processor
        self.is_training = is_training
        self.num_frames = config.num_frames
        self.image_size = config.image_size

        # Discover video files and assign labels
        self.samples: List[Tuple[str, int]] = []
        self.class_to_idx: Dict[str, int] = {}
        self._discover_videos()

    def _discover_videos(self):
        """Walk class subdirectories and collect (path, label) pairs."""
        if not os.path.isdir(self.root_dir):
            warnings.warn(f"Dataset directory not found: {self.root_dir}")
            return

        # Sort class names alphabetically for deterministic label assignment
        class_names = sorted([
            d for d in os.listdir(self.root_dir)
            if os.path.isdir(os.path.join(self.root_dir, d))
        ])

        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}

        for class_name, label in self.class_to_idx.items():
            class_dir = os.path.join(self.root_dir, class_name)
            for fname in sorted(os.listdir(class_dir)):
                if fname.lower().endswith(self.config.video_extensions):
                    self.samples.append((os.path.join(class_dir, fname), label))

        if len(self.samples) == 0:
            warnings.warn(
                f"No video files found in {self.root_dir}. "
                f"Expected subdirectories with video files "
                f"(extensions: {self.config.video_extensions})."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Optional[Dict]:
        """
        Load and preprocess a video.

        Returns:
            Dictionary with 'pixel_values' tensor and 'label' tensor,
            or None if the video is corrupted (handled by collate_fn).
        """
        video_path, label = self.samples[idx]

        try:
            frames = self._decode_video(video_path)
        except Exception as e:
            warnings.warn(f"Failed to decode video {video_path}: {e}")
            return None

        if frames is None or len(frames) == 0:
            warnings.warn(f"No frames extracted from {video_path}")
            return None

        # Temporal sampling: select exactly num_frames
        frames = self._temporal_sample(frames)

        # Spatial augmentation (training) or deterministic preprocessing (val/test)
        frames = self._spatial_transform(frames)

        # Normalize with VideoMAEImageProcessor
        # Processor expects list of numpy arrays: [num_frames, height, width, channels]
        inputs = self.processor(
            list(frames),
            return_tensors="pt",
        )

        pixel_values = inputs["pixel_values"].squeeze(0)  # Remove batch dim

        return {
            "pixel_values": pixel_values,
            "label": torch.tensor(label, dtype=torch.long),
        }

    def _decode_video(self, video_path: str) -> Optional[np.ndarray]:
        """
        Decode all frames from a video file using OpenCV.

        Returns:
            numpy array of shape (num_decoded_frames, H, W, 3) in RGB, or None.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR (OpenCV default) to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()

        if len(frames) == 0:
            return None

        return np.array(frames)

    def _temporal_sample(self, frames: np.ndarray) -> np.ndarray:
        """
        Uniformly sample exactly `num_frames` from the decoded frames.

        - If video has fewer frames than needed, loop the frames.
        - If video has more, sample uniformly spaced indices.
        """
        total = len(frames)
        target = self.num_frames

        if total == 0:
            return frames

        if total < target:
            # Loop frames to reach the target count
            indices = list(range(total))
            while len(indices) < target:
                indices.extend(range(total))
            indices = indices[:target]
        elif total == target:
            indices = list(range(total))
        else:
            # Uniform sampling
            if self.is_training:
                # Slightly randomized uniform sampling for training
                tick = total / target
                indices = [
                    int(tick * i + random.uniform(0, tick)) for i in range(target)
                ]
                indices = [min(idx, total - 1) for idx in indices]
            else:
                # Deterministic uniform sampling for val/test
                indices = np.linspace(0, total - 1, target, dtype=int).tolist()

        return frames[indices]

    def _spatial_transform(self, frames: np.ndarray) -> np.ndarray:
        """
        Apply spatial transformations to all frames consistently.

        Training: random resized crop + horizontal flip + mild color jitter.
        Validation/Test: resize + center crop.
        """
        if self.is_training:
            frames = self._random_resized_crop(frames, self.image_size)
            frames = self._random_horizontal_flip(frames, p=0.5)
            frames = self._color_jitter(
                frames,
                brightness=self.config.augmentation_brightness,
                contrast=self.config.augmentation_contrast,
                saturation=self.config.augmentation_saturation,
            )
        else:
            frames = self._resize_and_center_crop(frames, self.image_size)

        return frames

    def _random_resized_crop(
        self, frames: np.ndarray, target_size: int
    ) -> np.ndarray:
        """Random resized crop applied consistently to all frames."""
        _, h, w, _ = frames.shape
        min_dim = min(h, w)
        scale = random.uniform(
            self.config.augmentation_scale_min,
            self.config.augmentation_scale_max,
        )
        crop_size = int(min_dim * scale)
        top = random.randint(0, h - crop_size)
        left = random.randint(0, w - crop_size)
        frames = frames[:, top:top + crop_size, left:left + crop_size, :]
        resized = np.stack([
            cv2.resize(f, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
            for f in frames
        ])
        return resized

    def _resize_and_center_crop(
        self, frames: np.ndarray, target_size: int
    ) -> np.ndarray:
        """Resize shorter side to target_size, then center crop."""
        return resize_and_center_crop(
            frames,
            target_size,
            self.config.resize_shorter_side,
        )

    def _random_horizontal_flip(
        self, frames: np.ndarray, p: float = 0.5
    ) -> np.ndarray:
        """Flip all frames horizontally with probability p."""
        if random.random() < p:
            frames = frames[:, :, ::-1, :].copy()
        return frames

    def _color_jitter(
        self,
        frames: np.ndarray,
        brightness: float = 0.1,
        contrast: float = 0.1,
        saturation: float = 0.1,
    ) -> np.ndarray:
        """
        Apply mild color jitter consistently across all frames.

        Same jitter parameters are used for every frame in the clip
        to maintain temporal consistency.
        """
        b_factor = 1.0 + random.uniform(-brightness, brightness)
        frames = np.clip(frames * b_factor, 0, 255).astype(np.uint8)

        c_factor = 1.0 + random.uniform(-contrast, contrast)
        mean = frames.mean(axis=(1, 2, 3), keepdims=True)
        frames = np.clip((frames - mean) * c_factor + mean, 0, 255).astype(np.uint8)

        s_factor = 1.0 + random.uniform(-saturation, saturation)
        gray = np.mean(frames, axis=-1, keepdims=True)
        frames = np.clip(gray + (frames - gray) * s_factor, 0, 255).astype(np.uint8)

        return frames


def create_dataloaders(
    config: Config,
    processor: VideoMAEImageProcessor,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create training, validation, and test DataLoaders from folder structure.

    This is the legacy function that scans root_dir/train, root_dir/val,
    root_dir/test subdirectories. For FF++ pipeline, use create_ffpp_dataloaders.

    Args:
        config: Project configuration.
        processor: VideoMAEImageProcessor for normalization.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    train_dir = os.path.join(config.dataset_root, "train")
    val_dir = os.path.join(config.dataset_root, "val")
    test_dir = os.path.join(config.dataset_root, "test")

    train_dataset = VideoDataset(
        root_dir=train_dir,
        config=config,
        processor=processor,
        is_training=True,
    )
    val_dataset = VideoDataset(
        root_dir=val_dir,
        config=config,
        processor=processor,
        is_training=False,
    )
    test_dataset = VideoDataset(
        root_dir=test_dir,
        config=config,
        processor=processor,
        is_training=False,
    )

    print(f"Dataset sizes — Train: {len(train_dataset)}, "
          f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=config.device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=config.device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=config.device.type == "cuda",
    )

    return train_loader, val_loader, test_loader
