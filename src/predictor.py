"""
Inference predictor for video-level fake detection.

This module handles:
- Loading the trained VideoMAE checkpoint
- Decoding a single uploaded video
- Sampling multiple clips for robust prediction
- Running inference and aggregating clip-level predictions
- Returning final real/fake probabilities and confidence
"""

import os
import json
import cv2
import tempfile
import time
import warnings
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from transformers import (
    VideoMAEForVideoClassification,
    VideoMAEImageProcessor,
)

from .config import Config
from .model import load_checkpoint

# ADDED: Face detection and temporal analysis
from .data import (
    detect_face_first_frame,
    crop_face_consistent,
    resize_and_center_crop,
    RETINAFACE_AVAILABLE,
)


class VideoPredictor:
    """
    End-to-end video fake detection predictor.

    Loads a trained VideoMAE checkpoint and performs inference on
    individual video files. Supports multi-clip sampling with
    mean softmax probability aggregation for robust video-level
    predictions.
    """

    def __init__(
        self,
        checkpoint_path: str,
        class_names_path: Optional[str] = None,
        device: Optional[torch.device] = None,
        num_clips: Optional[int] = None,
        num_frames: Optional[int] = None,
        image_size: Optional[int] = None,
        use_face_cropping: Optional[bool] = None,
        face_expand_ratio: Optional[float] = None,
        enable_temporal_analysis: Optional[bool] = None,
        config: Optional[Config] = None,
    ):
        """
        Args:
            checkpoint_path: Path to the trained .pth checkpoint.
            class_names_path: Path to class_names.json. If None, inferred
                              from the checkpoint.
            device: Device for inference. Auto-detected if None.
            num_clips: Number of clips to sample from each video.
            num_frames: Frames per clip (must match model config).
            image_size: Spatial resolution (must match model config).
            use_face_cropping: Whether to use face detection for cropping.
            face_expand_ratio: Expansion ratio for face bounding box.
            enable_temporal_analysis: Whether to run frame-conditioned
                                      temporal analysis.
        """
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available()
            else torch.device("cpu")
        )
        preprocessing_config = config or Config()
        self.num_clips = (
            num_clips if num_clips is not None
            else preprocessing_config.num_clips_for_inference
        )
        self.num_frames = (
            num_frames if num_frames is not None
            else preprocessing_config.num_frames
        )
        self.image_size = (
            image_size if image_size is not None
            else preprocessing_config.image_size
        )
        self.resize_shorter_side = preprocessing_config.resize_shorter_side
        self.use_face_cropping = (
            use_face_cropping if use_face_cropping is not None
            else preprocessing_config.use_face_cropping
        )
        self.face_expand_ratio = (
            face_expand_ratio if face_expand_ratio is not None
            else preprocessing_config.face_expand_ratio
        )
        self.enable_temporal_analysis = (
            enable_temporal_analysis if enable_temporal_analysis is not None
            else preprocessing_config.enable_temporal_analysis
        )

        # Load model
        self.model, self.processor, self.checkpoint_meta = load_checkpoint(
            checkpoint_path, self.device
        )

        # Load class names
        self.class_names = self.checkpoint_meta.get("class_names", ["real", "fake"])
        if class_names_path and os.path.exists(class_names_path):
            with open(class_names_path, "r") as f:
                self.class_names = json.load(f)

        # Override from checkpoint if available
        if "num_frames" in self.checkpoint_meta:
            self.num_frames = self.checkpoint_meta["num_frames"]
        if "image_size" in self.checkpoint_meta:
            self.image_size = self.checkpoint_meta["image_size"]
        checkpoint_preprocessing = self.checkpoint_meta.get("preprocessing", {})
        self.resize_shorter_side = checkpoint_preprocessing.get(
            "resize_shorter_side", self.resize_shorter_side
        )
        self.face_expand_ratio = checkpoint_preprocessing.get(
            "face_expand_ratio", self.face_expand_ratio
        )
        self.use_face_cropping = checkpoint_preprocessing.get(
            "use_face_cropping", self.use_face_cropping
        )
        if self.checkpoint_meta.get("temporal_model_enabled", False):
            self.num_clips = self.checkpoint_meta.get(
                "temporal_segments", self.num_clips
            )

    def predict_video(self, video_path: str) -> Dict:
        """
        Predict whether a video is real or AI-generated/fake.

        Samples multiple clips from the video, runs inference on each,
        and aggregates predictions via mean softmax probabilities.

        Args:
            video_path: Path to the video file.

        Returns:
            Dictionary with:
                - 'prediction': class name (e.g., 'real' or 'fake')
                - 'confidence': confidence score (0-1)
                - 'probabilities': dict of class_name -> probability
                - 'num_clips_used': number of clips sampled
                - 'aggregation_method': 'mean_softmax'
                - 'temporal_stats': temporal analysis statistics
                - 'frame_scores': per-frame fake probabilities
                - 'mean_fake_probability': mean fake probability
                - 'temporal_variance': variance of frame scores
                - 'temporal_consistency_score': consistency score
        """
        # Decode video
        frames = self._decode_video(video_path)
        if frames is None or len(frames) == 0:
            raise ValueError(f"Could not decode video: {video_path}")

        # ADDED: Face detection for consistent cropping
        face_bbox = None
        if self.use_face_cropping and RETINAFACE_AVAILABLE:
            face_bbox = detect_face_first_frame(video_path, self.face_expand_ratio)

        # Sample multiple clips
        if hasattr(self.model, "temporal_aggregator"):
            clips = self._sample_temporal_segments(frames)
        else:
            clips = self._sample_clips(frames)

        self.model.eval()
        processed_clips = []
        for clip_frames in clips:
            processed = self._preprocess_clip(clip_frames, face_bbox=face_bbox)
            inputs = self.processor(list(processed), return_tensors="pt")
            processed_clips.append(inputs["pixel_values"].squeeze(0))

        with torch.no_grad():
            if hasattr(self.model, "temporal_aggregator"):
                pixel_values = torch.stack(processed_clips).unsqueeze(0)
                feature_start = time.perf_counter()
                outputs = self.model(pixel_values=pixel_values)
                feature_seconds = time.perf_counter() - feature_start
                mean_probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
                temporal_stats, segment_scores = (
                    self._temporal_feature_analysis(outputs)
                )
                temporal_stats["feature_extraction_seconds"] = feature_seconds
            else:
                all_probs = []
                for clip in processed_clips:
                    outputs = self.model(pixel_values=clip.unsqueeze(0))
                    all_probs.append(
                        F.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
                    )
                mean_probs = np.asarray(all_probs).mean(axis=0)
                temporal_stats = {}
                segment_scores = []

        # Determine prediction
        pred_idx = int(np.argmax(mean_probs))
        pred_label = self.class_names[pred_idx]
        confidence = float(mean_probs[pred_idx])

        # Per-class probabilities
        probabilities = {
            name: float(mean_probs[i])
            for i, name in enumerate(self.class_names)
        }

        return {
            "prediction": pred_label,
            "confidence": confidence,
            "probabilities": probabilities,
            "num_clips_used": len(clips),
            "aggregation_method": "mean_softmax",
            # ADDED: Temporal analysis results
            "temporal_stats": temporal_stats,
            "frame_scores": segment_scores,
            "segment_scores": segment_scores,
            "mean_fake_probability": temporal_stats.get("mean_fake_prob", confidence if pred_label == "fake" else 1 - confidence),
            "temporal_variance": temporal_stats.get("variance", 0.0),
            "temporal_consistency_score": temporal_stats.get("consistency_score", 1.0),
        }

    def _temporal_feature_analysis(self, outputs) -> Tuple[Dict, list]:
        """Measure variation across actual ordered VideoMAE segment features."""
        features = outputs.segment_features[0]
        attention = outputs.temporal_attention[0]
        if features.shape[0] < 2:
            return {
                "num_segments": int(features.shape[0]),
                "mean_feature_difference": 0.0,
                "mean_cosine_similarity": 1.0,
                "feature_variation": 0.0,
            }, attention.detach().cpu().tolist()

        differences = torch.linalg.vector_norm(features[1:] - features[:-1], dim=-1)
        cosine = F.cosine_similarity(features[1:], features[:-1], dim=-1)
        centered = features - features.mean(dim=0, keepdim=True)
        variation = torch.linalg.vector_norm(centered, dim=-1).mean()
        return {
            "num_segments": int(features.shape[0]),
            "mean_feature_difference": float(differences.mean().item()),
            "mean_cosine_similarity": float(cosine.mean().item()),
            "feature_variation": float(variation.item()),
            "segment_attention": attention.detach().cpu().tolist(),
        }, attention.detach().cpu().tolist()

    def predict_from_bytes(self, video_bytes: bytes, suffix: str = ".mp4") -> Dict:
        """
        Predict from raw video bytes (e.g., from a Flask file upload).

        Writes bytes to a temporary file, runs prediction, then cleans up.

        Args:
            video_bytes: Raw video file bytes.
            suffix: File extension for the temp file.

        Returns:
            Prediction dictionary (same as predict_video).
        """
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        try:
            result = self.predict_video(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        return result

    def _decode_video(self, video_path: str) -> Optional[np.ndarray]:
        """Decode all frames from a video file using OpenCV."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            warnings.warn(f"Cannot open video: {video_path}")
            return None

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()

        if len(frames) == 0:
            return None

        return np.array(frames)

    def _sample_clips(self, frames: np.ndarray) -> list:
        """
        Sample multiple clips from the video for aggregation.

        Each clip contains `num_frames` uniformly sampled frames.
        Clips are sampled from different temporal positions.
        """
        total_frames = len(frames)
        clips = []

        if total_frames <= self.num_frames:
            # Video is too short for multiple clips; use single clip with looping
            clip = self._sample_single_clip(frames, 0, total_frames)
            clips.append(clip)
        else:
            # Sample clips from evenly spaced starting positions
            max_start = total_frames - self.num_frames
            if self.num_clips == 1:
                starts = [max_start // 2]
            else:
                starts = np.linspace(0, max_start, self.num_clips, dtype=int).tolist()

            for start in starts:
                end = min(start + self.num_frames * 2, total_frames)
                clip = self._sample_single_clip(frames, start, end)
                clips.append(clip)

        return clips

    def _sample_temporal_segments(self, frames: np.ndarray) -> list:
        """Split a video into consecutive, non-overlapping real segments."""
        total = len(frames)
        segments = []
        for segment_index in range(self.num_clips):
            start = (segment_index * total) // self.num_clips
            end = ((segment_index + 1) * total) // self.num_clips
            segment = frames[start:max(end, start + 1)]
            segments.append(self._sample_single_clip(segment, 0, len(segment)))
        return segments

    def _sample_single_clip(
        self, frames: np.ndarray, start: int, end: int
    ) -> np.ndarray:
        """Sample exactly num_frames from frames[start:end] with looping."""
        segment = frames[start:end]
        total = len(segment)

        if total == 0:
            segment = frames
            total = len(segment)

        if total < self.num_frames:
            # Loop to reach target
            indices = list(range(total))
            while len(indices) < self.num_frames:
                indices.extend(range(total))
            indices = indices[:self.num_frames]
        elif total == self.num_frames:
            indices = list(range(total))
        else:
            # Uniform sampling
            indices = np.linspace(0, total - 1, self.num_frames, dtype=int).tolist()

        return segment[indices]

    def _preprocess_clip(self, frames: np.ndarray, face_bbox=None) -> np.ndarray:  # MODIFIED: added face_bbox parameter
        """
        Deterministic preprocessing for inference: resize + center crop.
        No random augmentation.
        """
        # ADDED: Face-consistent cropping when available
        if self.use_face_cropping and face_bbox is not None:
            return crop_face_consistent(frames, face_bbox, self.image_size)

        # EXISTING: Default center-crop behavior
        return resize_and_center_crop(
            frames,
            self.image_size,
            self.resize_shorter_side,
        )
