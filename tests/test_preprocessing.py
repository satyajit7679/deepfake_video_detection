import numpy as np

from src.data import resize_and_center_crop
from src.model import TemporalFeatureAggregator
from src.predictor import VideoPredictor
import torch


def test_deterministic_crop_produces_video_mae_frame_shape():
    frames = np.zeros((8, 320, 480, 3), dtype=np.uint8)
    cropped = resize_and_center_crop(frames, image_size=224, resize_shorter_side=256)

    assert cropped.shape == (8, 224, 224, 3)
    assert cropped.dtype == np.uint8
    assert cropped.min() >= 0
    assert cropped.max() <= 255


def test_short_video_sampling_repeats_frames_to_configured_length():
    predictor = VideoPredictor.__new__(VideoPredictor)
    predictor.num_frames = 8
    frames = np.arange(3 * 4 * 4 * 3, dtype=np.uint8).reshape(3, 4, 4, 3)

    sampled = predictor._sample_single_clip(frames, 0, len(frames))

    assert sampled.shape == (8, 4, 4, 3)
    np.testing.assert_array_equal(sampled[0], frames[0])
    np.testing.assert_array_equal(sampled[3], frames[0])
    np.testing.assert_array_equal(sampled[7], frames[1])


def test_processor_contract_is_channel_first_and_normalized():
    class FakeProcessor:
        def __call__(self, frames, return_tensors):
            array = np.asarray(frames, dtype=np.float32) / 255.0
            channel_first = np.transpose(array, (0, 3, 1, 2))
            return {"pixel_values": channel_first[None, ...]}

    frames = np.full((8, 224, 224, 3), 128, dtype=np.uint8)
    output = FakeProcessor()(list(frames), return_tensors="pt")["pixel_values"]

    assert output.shape == (1, 8, 3, 224, 224)
    assert 0.0 <= float(output.min()) <= float(output.max()) <= 1.0


def test_temporal_aggregator_preserves_ordered_segment_shape():
    aggregator = TemporalFeatureAggregator(
        hidden_size=16,
        num_heads=4,
        num_layers=1,
    )
    features = torch.randn(2, 4, 16)
    pooled, weights = aggregator(features)

    assert pooled.shape == (2, 16)
    assert weights.shape == (2, 4)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
