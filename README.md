# AI-Generated / Fake Video Detection Using VideoMAE

A complete, modular system for detecting AI-generated and deepfake videos using transfer learning with a pretrained [VideoMAE](https://huggingface.co/MCG-NJU/videomae-base) video transformer. Trained exclusively on the **FaceForensics++** dataset.

Training uses FaceForensics++ only. Celeb-DF-v2 is reserved for a separate,
zero-shot cross-dataset evaluation and is never used for fitting or
fine-tuning.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [FaceForensics++ Dataset](#faceforensics-dataset)
3. [VideoMAE Architecture](#videomae-architecture)
4. [Video Preprocessing Pipeline](#video-preprocessing-pipeline)
5. [Installation](#installation)
6. [Dataset Inspection](#dataset-inspection)
7. [Training](#training)
8. [Resuming Training](#resuming-training)
9. [Celeb-DF-v2 Zero-Shot Evaluation](#celeb-df-v2-zero-shot-evaluation)
10. [Flask Inference App](#flask-inference-app)
11. [Model Checkpoint](#model-checkpoint)
12. [Evaluation](#evaluation)
13. [Project Structure](#project-structure)
14. [Configuration](#configuration)
15. [Limitations](#limitations)

---

## Project Overview

This project builds a binary video classifier that determines whether a video is **Real** or **AI-Generated / Fake**. It uses:

- **VideoMAE** (`MCG-NJU/videomae-base`) — a Video Masked Autoencoder pretrained on Kinetics-400
- **Transfer learning** — the pretrained ViT encoder is fine-tuned with a new binary classification head
- **FaceForensics++** — the sole dataset for all training, validation, and testing
- **Celeb-DF-v2** — an untouched external dataset used only for zero-shot evaluation
- **Multi-clip inference** — multiple temporal clips are sampled from each video and predictions are aggregated via mean softmax probabilities

---

## FaceForensics++ Dataset

### Dataset Location

The dataset is expected to be pre-downloaded via KaggleHub on Google Colab. The default path is:

```
/root/.cache/kagglehub/datasets/xdxd003/ff-c23/versions/1/FaceForensics++_C23
```

This path can be overridden via:

1. **CLI argument:** `python train.py --dataset_path /your/path`
2. **Environment variable:** `export FACEFORENSICS_DATASET_PATH=/your/path`
3. **Config edit:** Modify `dataset_root` in `src/config.py`

For example, if you copy the dataset to Google Drive:

```
/content/drive/MyDrive/AI_Video_Detection/datasets/FaceForensics++_C23
```

### How the Dataset Is Downloaded

The dataset was downloaded using KaggleHub in a separate step (not during training):

```python
import kagglehub

ffpp_path = kagglehub.dataset_download("xdxd003/ff-c23")
```

> **Important:** The training script does NOT automatically download the dataset. The dataset must already exist at the specified path.

### How Videos Are Discovered

The training script recursively scans the dataset directory for video files (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`). It identifies real and fake videos by their folder names.

The training dataset must include both genuine and manipulated videos. A
manipulation-only export (for example, a root containing only
`Deepfakes/`, `Face2Face/`, `FaceShifter/`, `FaceSwap/`, `NeuralTextures/`,
or `DeepFakeDetection/`) is intentionally rejected. Add the official
`original_sequences/` videos to the same dataset root; never relabel a
manipulation directory as genuine.

### Labeling Rules

| Label | Value | Folder Keywords |
|-------|-------|-----------------|
| **Real** | `0` | `original_sequences`, `original`, `real` |
| **Fake** | `1` | `manipulated_sequences`, `DeepFakes`, `Face2Face`, `FaceSwap`, `FaceShifter`, `NeuralTextures`, `DeepFakeDetection` |

The expected FaceForensics++ structure:

```
FaceForensics++_C23/
├── original_sequences/
│   └── youtube/
│       └── c23/
│           └── videos/
│               ├── 000.mp4       ← real (label 0)
│               ├── 001.mp4
│               └── ...
└── manipulated_sequences/
    ├── DeepFakes/
    │   └── c23/
    │       └── videos/
    │           ├── 000_003.mp4   ← fake (label 1)
    │           └── ...
    ├── Face2Face/
    │   └── c23/videos/...
    ├── FaceSwap/
    │   └── c23/videos/...
    └── NeuralTextures/
        └── c23/videos/...
```

Folder matching is case-insensitive, and fake-folder matches take precedence over real-folder matches. The actual folder structure is verified at runtime. Training stops if videos are found in an unrecognized folder or if either the real or fake class is missing.

### Train / Validation / Test Split

- **80%** training, **10%** validation, **10%** testing
- Split at the **source-group level** (not video, frame, or clip level)
- **Source-video grouping**: FF++ videos like `000_003.mp4` are grouped with original `000.mp4`; the second numeric component is treated as a manipulation/target ID
- **Stratified** by group composition to preserve class balance, including mixed real/fake groups
- **Fixed seed** (`42`) for reproducibility
- A manifest, grouping-rule version, and seed are stored in the CSV; stale splits are regenerated
- A source-overlap audit is written to `outputs/dataset_split_leakage_audit.txt`

The split is saved to `outputs/dataset_split.csv`:

```csv
video_path,label,split,source_id,split_seed,grouping_rule,dataset_manifest
/path/to/000.mp4,0,train,000,42,ffpp_source_v2,<sha256>
/path/to/000_003.mp4,1,train,000,42,ffpp_source_v2,<sha256>
```

If the CSV already exists, it is reused automatically to maintain consistency between runs.

---

## VideoMAE Architecture

[VideoMAE](https://arxiv.org/abs/2203.12602) (Video Masked Autoencoder) is a self-supervised video representation learning method based on Vision Transformers (ViT).

### Key Specifications

| Parameter | Value |
|-----------|-------|
| **Model** | `MCG-NJU/videomae-base` |
| **Architecture** | ViT-Base (12 layers, 768-dim, 12 heads) |
| **Pretraining** | Kinetics-400 (masked autoencoding) |
| **Input frames** | 16 |
| **Spatial resolution** | 224 × 224 |
| **Input tensor shape** | `(batch, channels=3, frames=16, height=224, width=224)` |
| **Normalization** | ImageNet mean/std via `VideoMAEImageProcessor` |

### Transfer Learning Setup

```
Pretrained VideoMAE Encoder (frozen or fine-tuned)
    ↓
Layer Norm (fc_norm)
    ↓
Linear(768, 2)  ← New binary classification head
    ↓
Softmax → [real_probability, fake_probability]
```

The original 400-class Kinetics head is replaced with a 2-class head. The pretrained encoder weights provide strong spatiotemporal features that transfer to fake detection.

### Loss Function

- **2 output logits** → `CrossEntropyLoss` → `argmax` for prediction
- Label 0 = real, Label 1 = fake

---

## Video Preprocessing Pipeline

```
Original Video File (.mp4/.avi/.mov/.mkv)
    ↓
Video Decoding (OpenCV cv2.VideoCapture)
    ↓
BGR to RGB conversion
    ↓
Temporal Frame Sampling (16 frames, uniform spacing)
    ↓
Spatial Preprocessing
    ├── Training: Random resized crop + Horizontal flip + Color jitter
    └── Val/Test: Resize + Center crop (deterministic)
    ↓
ImageNet Normalization (VideoMAEImageProcessor)
    ↓
Tensor: (1, 3, 16, 224, 224)
    ↓
VideoMAE Forward Pass
    ↓
Binary Classification: Real / Fake
```

### Training Augmentation
- **Random resized crop** (scale 0.7–1.0): Applied consistently to all 16 frames
- **Random horizontal flip** (p=0.5): All frames flipped together
- **Color jitter** (brightness/contrast/saturation ±0.1): Same parameters for all frames

### Video Handling
- **Short videos** (< 16 frames): Frames are looped to reach 16
- **Corrupted videos**: Skipped with a warning, training continues

---

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU recommended (CPU works but is slow)

### Setup

```bash
# Clone or navigate to the project
cd <project_directory>

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- `torch` >= 2.0.0
- `transformers` >= 4.30.0
- `opencv-python` >= 4.8.0
- `Flask` >= 3.0.0
- `retina-face` >= 0.0.17
- `scikit-learn` >= 1.3.0
- `matplotlib`, `seaborn`, `tqdm`, `numpy`, `Pillow`

### GPU Recommendations

| GPU VRAM | Recommended Settings |
|----------|---------------------|
| **16 GB+** (T4, V100) | `batch_size=4`, full fine-tuning |
| **8–12 GB** | `batch_size=2`, `freeze_backbone=True` |
| **< 8 GB** | `batch_size=1`, `freeze_backbone=True`, `gradient_accumulation_steps=4` |
| **CPU only** | `batch_size=1`, `freeze_backbone=True`, `use_mixed_precision=False` |

---

## Dataset Inspection

Before training, you can inspect the dataset structure:

```bash
python train.py --inspect_only
python train.py --inspect_only --dataset_path /path/to/FaceForensics++_C23
```

This will print:
- Dataset root and existence check
- Total video count and extensions found
- All parent folder names with video counts
- First 10 video paths
- Category detection (real/fake) for each folder
- Real vs fake video counts

---

## Training

### Quick Start

```bash
# Debug run (uses configured video caps)
python train.py

# Full baseline experiment (uses every discovered video)
python train.py --full_dataset --epochs 20

# Custom dataset path
python train.py --dataset_path /path/to/FaceForensics++_C23

# Custom hyperparameters
python train.py --epochs 10 --batch_size 2 --num_frames 16
```

### What Happens

1. Validates the FaceForensics++ dataset path
2. Inspects and discovers all video files
3. Assigns real/fake labels based on folder names
4. Creates (or reuses) the train/val/test split CSV
5. Loads one real + one fake video as a sanity check
6. Creates DataLoaders from the split
7. Loads `MCG-NJU/videomae-base` with a new 2-class head
8. Trains with AdamW optimizer, cosine LR schedule, and early stopping
9. Saves the best model (by validation loss) to `outputs/checkpoints/best_model.pt`
10. Evaluates on the test set after training
11. Saves training history to `outputs/training_history.csv`
12. Saves a confusion matrix image

### Training Outputs

```
outputs/
├── dataset_split.csv           # Train/val/test split
├── training_history.csv        # Per-epoch metrics
├── baseline_metrics.json       # Final test metrics
├── training_config.json        # Configuration snapshot
├── confusion_matrix.png        # Test evaluation
└── checkpoints/
    ├── best_model.pt           # Model weights + metadata
    └── class_names.json        # ["real", "fake"]
```

---

## Resuming Training

```bash
# Resume from the latest complete training state
python train.py --resume outputs/checkpoints/latest_resume.pt

# Evaluate only (no training)
python train.py --test_only
python train.py --test_only --resume outputs/checkpoints/best_model.pt
```

---

## Celeb-DF-v2 Zero-Shot Evaluation

Obtain Celeb-DF-v2 from its official distribution page:
[Celeb-DF project page](https://cse.buffalo.edu/~siweilyu/celeb-deepfakeforensics.html).
Download and extract it separately; this project does not redistribute or
automatically download the dataset.

The extracted root must contain `Celeb-real/`, `YouTube-real/`, and
`Celeb-synthesis/`. Genuine videos receive label `0`, while synthesized
videos receive label `1`. Every discovered path is checked for existence and
first-frame decoding before evaluation.

Run evaluation with the best FaceForensics++ checkpoint:

```powershell
python train.py --test_only --evaluate_celebdf `
  --celebdf_path C:\path\to\Celeb-DF-v2
```

This performs no training or fine-tuning on Celeb-DF-v2. It uses the
checkpoint's frame count, 224x224 preprocessing, RGB conversion, and
pretrained VideoMAE image-processor normalization. Results are saved in
`outputs/celebdf_v2_zero_shot.json`, with confusion and ROC plots under
`outputs/celebdf_v2/`.

The JSON compares FaceForensics++ test metrics with Celeb-DF-v2 accuracy,
precision, recall, macro F1, ROC-AUC, and confusion matrix results. Use
`--max_celebdf_videos N` only for debugging; final experiments should use all
videos.

### Methodology and limitations

The model is selected using FaceForensics++ validation loss, evaluated on the
untouched FaceForensics++ test split, and then evaluated directly on
Celeb-DF-v2 with identical preprocessing and class mapping. The datasets
differ in identities, compression, source material, and synthesis pipeline, so
cross-dataset performance may be lower and does not establish universal
deepfake detection. The first-frame check does not guarantee every later frame
is intact; the loader still skips videos that fail during full clip decoding.

## Ablation Studies

Run the controlled ablation suite with one shared, leakage-free FF++ split:

```powershell
python run_ablation.py --dataset_path C:\path\to\FaceForensics++_C23 `
  --epochs 20 --seeds 42 43 --full_dataset
```

The runner supports `--experiments A0 A1 A2` for a subset. Its experiments
include:

| ID | Configuration | Purpose |
|---|---|---|
| A0 | Original VideoMAE baseline | Reference |
| A1 | Baseline + face cropping | Face preprocessing |
| A2 | Baseline + multi-clip inference | Inference aggregation |
| A3 | Temporal-only feature aggregation | Genuine temporal analysis |
| A4 | Spatial-temporal concatenation | Feature fusion |
| A5 | Full proposed model | Combined system |
| B1/B2 | Frozen / fully fine-tuned encoder | Optimization comparison |
| C1/C2 | 8 / 16 sampled frames | Temporal sampling |

Each run records its seed, configuration, training time, inference latency,
GPU peak memory (when CUDA is available), metrics, and confusion matrix.
Temporal runs separately report feature-difference and cosine-similarity
statistics. The old repeated-frame frame-conditioned method is not used as a
primary model because it does not measure genuine temporal change; genuine
ordered segment features are reported instead.

Results are written to `outputs/ablation/`:

```
ablation_results.csv
ablation_results.json
ablation_results.md
ablation_macro_f1.png
shared_dataset_split.csv
<experiment>_seed<seed>/metrics.json
```

The Markdown table reports mean +/- standard deviation across requested seeds.
If `--celebdf_path` is supplied, the two strongest completed runs by macro F1
are also evaluated zero-shot on Celeb-DF-v2 under
`outputs/ablation/cross_dataset/`. This external evaluation never trains or
fine-tunes on Celeb-DF-v2.

## Flask Inference App

### Run

```bash
python app.py
```

Open http://127.0.0.1:5000 in a browser.

### Features
1. Upload a video file (MP4, AVI, MOV, MKV, WebM)
2. Validate the extension and confirm the file contains decodable video frames
3. Click **Detect Video** to run inference
4. See results:
   - **Real** or **AI-Generated / Fake** label
   - Confidence score
   - Fake / Real probability bars
   - Technical details (clips sampled, aggregation method, checkpoint used)

### Requirements
- A trained model must exist at `outputs/checkpoints/best_model.pt`
- The app does **not** train the model — it only performs inference
- Uploads are limited to 500 MB and are removed after inference
- The model checkpoint is loaded once and reused for subsequent requests

![Flask inference interface](docs/screenshots/flask-interface.svg)

### Example predictions

| Upload | Example result | Interpretation |
|---|---|---|
| `original_sequences/youtube/c23/videos/000.mp4` | `REAL` — 98.4% confidence | Original source video |
| `manipulated_sequences/Face2Face/c23/videos/000_003.mp4` | `AI-GENERATED / FAKE` — 96.7% confidence | Face2Face manipulation |

---

## Model Checkpoint

### Saved Files

```
outputs/checkpoints/
├── best_model.pt           # Model weights + metadata
├── latest_resume.pt        # Full optimizer/scheduler/scaler/RNG resume state
└── class_names.json        # ["real", "fake"]
```

### Checkpoint Contents

The `.pt` file contains:
- `model_state_dict`: Trained model weights
- `model_name`: `"MCG-NJU/videomae-base"`
- `num_labels`: `2`
- `class_names`: `["real", "fake"]`
- `num_frames`: `16`
- `image_size`: `224`
- `epoch`: Best epoch number
- `val_loss`: Validation loss at best epoch
- `val_accuracy`: Validation accuracy at best epoch

---

## Evaluation

The model is evaluated at the **video level** on the held-out test set.

### Metrics
- **Accuracy**: Overall correct predictions
- **Precision**: True positives / (true positives + false positives)
- **Recall**: True positives / (true positives + false negatives)
- **F1-score**: Harmonic mean of precision and recall
- **Classification report**: Per-class metrics
- **Confusion matrix**: Saved as `outputs/confusion_matrix.png`
- **Training history**: Saved as `outputs/training_history.csv`

### Multi-Clip Aggregation

During inference (Flask app), multiple clips are sampled from each video:
1. Sample `N` clips from evenly spaced temporal positions
2. Run each clip through the model independently
3. Average the softmax probabilities across all clips
4. Final prediction = argmax of the averaged probabilities

---

## Project Structure

```
├── app.py                  # Flask UI (inference only)
├── train.py                # Training entry point (FaceForensics++ pipeline)
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── src/
│   ├── __init__.py         # Package init
│   ├── config.py           # All configuration (paths, hyperparameters, device)
│   ├── data.py             # FF++ discovery, splitting, dataset, DataLoaders
│   ├── model.py            # VideoMAE model creation & head replacement
│   ├── engine.py           # Training/validation loops, evaluation, history CSV
│   └── predictor.py        # Inference: load model, predict video
│
└── outputs/                # Created during training
    ├── dataset_split.csv
    ├── training_history.csv
    ├── confusion_matrix.png
    └── checkpoints/
        ├── best_model.pt
        └── class_names.json
```

### Module Responsibilities

| Module | Responsibility |
|--------|---------------|
| `config.py` | Centralized configuration (FF++ path, hyperparameters, device) |
| `data.py` | FF++ discovery, labeling, CSV splitting, video dataset, DataLoaders |
| `model.py` | VideoMAE model creation, head replacement, checkpoint I/O |
| `engine.py` | Training/validation loops, early stopping, test evaluation, history CSV |
| `predictor.py` | Inference: multi-clip sampling, aggregation, prediction |
| `train.py` | Training entry point with argparse (orchestrates the FF++ pipeline) |
| `app.py` | Flask web interface (inference only) |

---

## Configuration

All configuration is centralized in `src/config.py`. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_name` | `MCG-NJU/videomae-base` | Hugging Face model ID |
| `num_frames` | `16` | Frames per clip (match model config) |
| `image_size` | `224` | Spatial resolution |
| `batch_size` | `4` | Training batch size |
| `learning_rate` | `1e-4` | AdamW learning rate |
| `epochs` | `20` | Maximum training epochs |
| `patience` | `5` | Early stopping patience |
| `freeze_backbone` | `False` | Freeze encoder for head-only training |
| `use_mixed_precision` | `True` | FP16 on CUDA |
| `gradient_accumulation_steps` | `1` | Accumulate gradients |
| `num_clips_for_inference` | `4` | Clips per video during inference |
| `seed` | `42` | Random seed for reproducibility |
| `train_ratio` | `0.80` | Training split ratio |
| `val_ratio` | `0.10` | Validation split ratio |
| `test_ratio` | `0.10` | Test split ratio |
| `dataset_root` | FF++ Colab path | Dataset directory |
| `checkpoint_dir` | `outputs/checkpoints` | Where to save checkpoints |

### CLI Arguments

| Argument | Description |
|----------|-------------|
| `--dataset_path` | Override dataset root path |
| `--epochs` | Override number of epochs |
| `--batch_size` | Override batch size |
| `--num_frames` | Override frames per clip |
| `--resume` | Resume from a checkpoint file |
| `--test_only` | Evaluate on test set only (no training) |
| `--inspect_only` | Print dataset structure and exit |
| `--celebdf_path` | Path to Celeb-DF-v2 for zero-shot evaluation |
| `--evaluate_celebdf` | Evaluate the best FF++ checkpoint on Celeb-DF-v2 |
| `--max_celebdf_videos` | Optional cap for a debugging evaluation |

---

## Limitations

> **Important:** Read these limitations carefully before using this system.

1. **Dataset-specific performance**: The model is trained on FaceForensics++ (C23 compression). It may perform differently on videos from unseen AI generators, different domains, codecs, resolutions, or compression levels.

2. **Generator-specific patterns**: FaceForensics++ covers DeepFakes, Face2Face, FaceSwap, and NeuralTextures methods. The model may not generalize to other generation methods (e.g., text-to-video, Sora, Runway, Pika).

3. **Confidence ≠ proof**: The confidence score is a model probability estimate, not forensic proof of authenticity.

4. **False positives and negatives**: The model can produce both false positives (real videos classified as fake) and false negatives (fake videos classified as real).

5. **Compression artifacts**: Heavy video compression or re-encoding can introduce artifacts the model may confuse with AI-generation artifacts.

6. **Domain mismatch**: FaceForensics++ contains face-centric videos. The model may not work well on non-face content.

7. **Adversarial robustness**: Not evaluated against adversarial attacks or deliberate evasion techniques.

8. **Not for high-stakes forensics**: Do not use as the sole basis for legal, journalistic, or other high-stakes decisions.

9. **Computational requirements**: VideoMAE requires significant GPU memory for training. Inference is feasible on CPU but slower.

10. **Evolving landscape**: AI video generation technology is rapidly advancing. Regular retraining on updated datasets is recommended.

---

## License

This project uses the pretrained `MCG-NJU/videomae-base` model. Please refer to the [model card](https://huggingface.co/MCG-NJU/videomae-base) for its licensing terms. The VideoMAE architecture is described in [Tong et al., 2022](https://arxiv.org/abs/2203.12602).
