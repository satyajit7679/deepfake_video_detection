"""
Usage:
    pip install -r requirements.txt
    python app.py
    then open http://127.0.0.1:5000

This application does NOT train the model.
It loads the existing trained checkpoint and performs inference only.
"""

import os
import uuid
import logging

import cv2
from flask import Flask, render_template_string, request

from src.config import Config
from src.predictor import VideoPredictor

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
logger = logging.getLogger(__name__)

config = Config()
_predictor = None


def load_predictor():
    """Load the trained VideoMAE model once and reuse it."""
    global _predictor
    if _predictor is not None:
        return _predictor

    if not os.path.exists(config.checkpoint_path):
        return None

    try:
        _predictor = VideoPredictor(
            checkpoint_path=config.checkpoint_path,
            class_names_path=config.class_names_path,
            num_clips=config.num_clips_for_inference,
            num_frames=config.num_frames,
            image_size=config.image_size,
            config=config,
        )
    except Exception:
        logger.exception("Unable to load inference checkpoint")
        return None
    return _predictor


def _is_decodable_video(video_path: str) -> bool:
    """Confirm that the upload is a readable video, not just a valid suffix."""
    capture = cv2.VideoCapture(video_path)
    try:
        if not capture.isOpened():
            return False
        readable, _ = capture.read()
        return bool(readable)
    finally:
        capture.release()


def _remove_upload(path: str) -> None:
    """Remove a generated upload file without masking the request result."""
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        logger.warning("Unable to remove temporary upload", exc_info=True)


PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>AI Video Detector — Real or Fake?</title>
    <style>
        body {
            font-family: Arial, Helvetica, sans-serif;
            background: #ffffff;
            color: #111111;
            margin: 0;
        }
        .container { max-width: 700px; margin: 0 auto; padding: 2rem 1rem; }
        h1 { margin-bottom: 0.25rem; }
        .muted { color: #6b7280; }
        .box { border: 1px solid #e5e7eb; background: #f5f5f5; border-radius: 6px; padding: 1rem; margin: 1rem 0; }
        .error { background: #fef2f2; border-color: #fca5a5; color: #991b1b; }
        .real { background: #f0fdf4; border-color: #86efac; color: #166534; }
        .fake { background: #fef2f2; border-color: #fca5a5; color: #991b1b; }
        video { width: 100%; margin: 1rem 0; }
        button { padding: 0.6rem 1.2rem; font-size: 1rem; cursor: pointer; }
        progress { width: 100%; height: 14px; }
        table { border-collapse: collapse; width: 100%; }
        td, th { border: 1px solid #e5e7eb; padding: 0.4rem 0.6rem; text-align: left; }
        code { background: #f5f5f5; padding: 0.1rem 0.3rem; }
        hr { border: none; border-top: 1px solid #e5e7eb; margin: 2rem 0 1rem; }
        .caption { font-size: 0.85rem; color: #6b7280; }
    </style>
</head>
<body>
<div class="container">
    <h1>AI Video Detector</h1>
    <p class="muted">Detect AI-generated and deepfake videos using VideoMAE.</p>

    {% if model_error %}
        <div class="box error">{{ model_error }}</div>
    {% else %}
        <form method="post" action="/" enctype="multipart/form-data">
            <p><label for="video">Upload a video file (MP4, AVI, MOV, MKV, WebM)</label></p>
            <input type="file" id="video" name="video"
                   accept=".mp4,.avi,.mov,.mkv,.webm" required>

            <video id="preview" controls
                   {% if video_url %}src="{{ video_url }}"{% else %}style="display:none"{% endif %}></video>

            <button type="submit" id="detect_btn">Detect Video</button>
            <span id="status" class="muted"></span>
        </form>

        {% if error %}
            <div class="box error">{{ error }}</div>
        {% endif %}

        {% if result %}
            <h2>Result</h2>
            <div class="box {{ 'real' if result.is_real else 'fake' }}">
                <strong>{{ result.label }}</strong> — Confidence: {{ result.confidence }}
            </div>

            <p>Fake probability: {{ result.fake_pct }}</p>
            <progress value="{{ result.fake_prob }}" max="1"></progress>

            <p>Real probability: {{ result.real_pct }}</p>
            <progress value="{{ result.real_prob }}" max="1"></progress>

            <details style="margin-top: 1rem;">
                <summary>Technical Details</summary>
                <table>
                    <tr><th>Metric</th><th>Value</th></tr>
                    <tr><td>Clips sampled</td><td>{{ result.num_clips }}</td></tr>
                    <tr><td>Aggregation</td><td>{{ result.aggregation }}</td></tr>
                    <tr><td>Fake probability</td><td>{{ result.fake_exact }}</td></tr>
                    <tr><td>Real probability</td><td>{{ result.real_exact }}</td></tr>
                    <tr><td>Model</td><td>VideoMAE (MCG-NJU/videomae-base)</td></tr>
                    <tr><td>Checkpoint</td><td><code>{{ checkpoint_path }}</code></td></tr>
                </table>
            </details>
        {% endif %}
    {% endif %}

    <hr>
</div>

<script>
    // Show a preview of the chosen video before submitting
    const input = document.getElementById("video");
    const preview = document.getElementById("preview");
    const form = document.querySelector("form");
    const status = document.getElementById("status");

    if (input) {
        input.addEventListener("change", () => {
            const file = input.files[0];
            if (file) {
                preview.src = URL.createObjectURL(file);
                preview.style.display = "block";
            }
        });
        form.addEventListener("submit", () => {
            document.getElementById("detect_btn").disabled = true;
            status.textContent = "Analyzing video... This may take a moment.";
        });
    }
</script>
</body>
</html>
"""


@app.route("/uploads/<name>")
def uploaded_video(name):
    return ("Not found", 404)


@app.errorhandler(413)
def request_entity_too_large(_error):
    return render_template_string(
        PAGE,
        model_error=None,
        error="The uploaded video is too large. Maximum size is 500 MB.",
        result=None,
        video_url=None,
        checkpoint_path=config.checkpoint_path,
    ), 413


@app.route("/", methods=["GET", "POST"])
def index():
    model_error = None
    error = None
    result = None
    video_url = None

    # Check model availability
    if not os.path.exists(config.checkpoint_path):
        model_error = (
            f"Trained model not found at '{config.checkpoint_path}'. "
            f"Please train the model first: python train.py"
        )
        return render_template_string(
            PAGE, model_error=model_error, checkpoint_path=config.checkpoint_path
        )

    if request.method == "POST":
        predictor = load_predictor()
        if predictor is None:
            model_error = "Failed to load the model."
            return render_template_string(
                PAGE, model_error=model_error, checkpoint_path=config.checkpoint_path
            )

        file = request.files.get("video")
        if file is None or file.filename == "":
            error = "Please choose a video file."
        else:
            suffix = os.path.splitext(file.filename)[1].lower()
            if suffix not in ALLOWED_EXTENSIONS:
                error = "Unsupported format. Supported formats: MP4, AVI, MOV, MKV, WebM."
            else:
                try:
                    video_bytes = file.read()
                    if not video_bytes:
                        error = "The uploaded file is empty."
                        raise ValueError("empty upload")

                    saved_name = f"{uuid.uuid4().hex}{suffix}"
                    upload_path = os.path.join(UPLOAD_DIR, saved_name)
                    try:
                        with open(upload_path, "wb") as output:
                            output.write(video_bytes)
                        if not _is_decodable_video(upload_path):
                            error = "The uploaded file is not a readable video."
                        else:
                            r = predictor.predict_video(upload_path)
                            is_real = r["prediction"].lower() == "real"
                            fake_prob = r["probabilities"].get("fake", 0)
                            real_prob = r["probabilities"].get("real", 0)
                            result = {
                                "is_real": is_real,
                                "label": "REAL" if is_real else "AI-GENERATED / FAKE",
                                "confidence": f"{r['confidence']:.1%}",
                                "fake_prob": fake_prob,
                                "real_prob": real_prob,
                                "fake_pct": f"{fake_prob:.1%}",
                                "real_pct": f"{real_prob:.1%}",
                                "fake_exact": f"{fake_prob:.6f}",
                                "real_exact": f"{real_prob:.6f}",
                                "num_clips": r["num_clips_used"],
                                "aggregation": r["aggregation_method"],
                            }
                    except (OSError, ValueError, RuntimeError):
                        logger.exception("Video upload or inference failed")
                        error = "The video could not be processed. Please try another file."
                    finally:
                        _remove_upload(upload_path)
                except ValueError:
                    pass

    return render_template_string(
        PAGE,
        model_error=model_error,
        error=error,
        result=result,
        video_url=video_url,
        checkpoint_path=config.checkpoint_path,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)