"""
app.py
------
Flask web application for real-time nerve segmentation.

Features:
  - Upload ultrasound image via browser
  - Preprocess and predict using trained U-Net model
  - Display original image, predicted mask, and red overlay
  - Download results

Usage:
    python app.py
    Open browser at: http://localhost:5000
"""

import os
import io
import base64
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
import tensorflow as tf

# ── Project utilities ──
from utils import combined_loss, dice_loss, create_overlay

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
MODEL_PATH   = "model.h5"
IMG_SIZE     = (128, 128)
THRESHOLD    = 0.5
UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}

# ─── APP SETUP ────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ─── LOAD MODEL (once at startup) ─────────────────────────────────────────────
print("[INFO] Loading model...")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found at '{MODEL_PATH}'. Run train.py first."
    )

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"combined_loss": combined_loss, "dice_loss": dice_loss}
)
print("[INFO] Model loaded successfully.")


# ─── HELPER FUNCTIONS ─────────────────────────────────────────────────────────

def allowed_file(filename):
    """Check if file has an allowed image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(file_bytes):
    """
    Preprocesses raw image bytes for model inference.

    Steps:
      1. Decode image bytes
      2. Convert to grayscale
      3. Resize to (128, 128)
      4. Normalize to [0, 1]
      5. Add batch + channel dimensions

    Returns:
        img_input: shape (1, 128, 128, 1) float32 tensor
        img_display: (128, 128) float32 for visualization
    """
    # Decode from bytes
    nparr = np.frombuffer(file_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError("Could not decode the uploaded image. Please upload a valid image file.")

    # Preprocess
    img_resized  = cv2.resize(img, IMG_SIZE)
    img_norm     = img_resized.astype(np.float32) / 255.0
    img_display  = img_norm.copy()
    img_input    = img_norm[np.newaxis, :, :, np.newaxis]   # (1,128,128,1)

    return img_input, img_display


def ndarray_to_base64(img_array, is_rgb=False):
    """
    Converts a numpy array to a base64-encoded PNG string for HTML embedding.

    Args:
        img_array: numpy array, either float [0,1] or uint8 [0,255]
        is_rgb:    True if array is RGB (H,W,3), False for grayscale
    """
    if img_array.dtype != np.uint8:
        img_array = (img_array * 255).astype(np.uint8)

    if is_rgb:
        encode_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    else:
        encode_img = img_array

    _, buffer = cv2.imencode(".png", encode_img)
    b64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/png;base64,{b64}"


# ─── ROUTES ───────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Render the main upload page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handles image upload and returns segmentation results as JSON.

    Returns JSON with:
        original:  base64 PNG of the input image
        mask:      base64 PNG of the binary predicted mask
        overlay:   base64 PNG of image + red mask overlay
        confidence: mean prediction confidence (%)
    """
    # ── Validate upload ──
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Please select an image."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    try:
        # ── Read and preprocess ──
        file_bytes = file.read()
        img_input, img_display = preprocess_image(file_bytes)

        # ── Predict ──
        prediction = model.predict(img_input, verbose=0)   # (1,128,128,1)
        pred_map   = prediction[0, :, :, 0]                # (128,128)

        # ── Threshold mask ──
        pred_mask  = (pred_map > THRESHOLD).astype(np.float32)

        # ── Overlay ──
        overlay = create_overlay(img_display, pred_mask, alpha=0.5)

        # ── Confidence ──
        confidence = float(pred_map.mean() * 100)
        nerve_area = float(pred_mask.mean() * 100)         # % pixels classified as nerve

        # ── Encode to base64 for frontend ──
        original_b64 = ndarray_to_base64(img_display, is_rgb=False)
        mask_b64     = ndarray_to_base64(pred_mask,   is_rgb=False)
        overlay_b64  = ndarray_to_base64(overlay,     is_rgb=True)

        return jsonify({
            "original":   original_b64,
            "mask":       mask_b64,
            "overlay":    overlay_b64,
            "confidence": round(confidence, 2),
            "nerve_area": round(nerve_area, 2),
        })

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        return jsonify({"error": "Internal server error during prediction."}), 500


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large. Maximum size is 16MB."}), 413


# ─── ENTRY POINT ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  Nerve Segmentation — Real-Time Demo")
    print("  Open your browser at: http://localhost:5000")
    print("=" * 55 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
