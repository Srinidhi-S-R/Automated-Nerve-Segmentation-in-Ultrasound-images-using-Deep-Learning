"""
train.py
--------
End-to-end training pipeline for Nerve Segmentation U-Net.

Usage:
    python train.py

Expects:
    dataset/
        image/   ← ultrasound images
        mask/    ← binary segmentation masks
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)

# ── Project modules ──
from model import build_unet
from utils import (
    load_dataset, split_dataset,
    combined_loss, dice_loss,
    evaluate_model,
    plot_training_history, plot_predictions
)

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
IMAGE_DIR    = "dataset/image"
MASK_DIR     = "dataset/mask"
IMG_SIZE     = (128, 128, 1)
BATCH_SIZE   = 8
EPOCHS       = 7      # Increase for better results; early stopping will cut short
LEARNING_RATE = 1e-3
MODEL_SAVE_PATH = "model.h5"
SEED = 42

# Ensure static folder exists for saving plots
os.makedirs("static", exist_ok=True)

# ─── REPRODUCIBILITY ──────────────────────────────────────────────────────────
np.random.seed(SEED)
tf.random.set_seed(SEED)


def main():
    # ── 1. Load Data ──────────────────────────────────────────────────────────
    print("\n[STEP 1] Loading dataset...")
    if not os.path.isdir(IMAGE_DIR):
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")
    if not os.path.isdir(MASK_DIR):
        raise FileNotFoundError(f"Mask directory not found: {MASK_DIR}")

    images, masks = load_dataset(IMAGE_DIR, MASK_DIR)
    print(f"         Images shape : {images.shape}")
    print(f"         Masks  shape : {masks.shape}")
    print(f"         Pixel range  : [{images.min():.2f}, {images.max():.2f}]")
    print(f"         Mask unique  : {np.unique(masks)}")

    # ── 2. Split Dataset ──────────────────────────────────────────────────────
    print("\n[STEP 2] Splitting dataset (80% train / 20% test)...")
    X_train, X_test, y_train, y_test = split_dataset(images, masks, test_size=0.2, seed=SEED)
    print(f"         Train: {X_train.shape[0]} samples")
    print(f"         Test : {X_test.shape[0]} samples")

    # ── 3. Build Model ────────────────────────────────────────────────────────
    print("\n[STEP 3] Building U-Net model...")
    model = build_unet(input_shape=IMG_SIZE)
    model.summary()

    # ── 4. Compile ────────────────────────────────────────────────────────────
    print("\n[STEP 4] Compiling model...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=combined_loss,           # BCE + Dice Loss
        metrics=["accuracy"]
    )

    # ── 5. Callbacks ──────────────────────────────────────────────────────────
    print("\n[STEP 5] Setting up callbacks...")
    callbacks = [
        # Save best model based on validation loss
        ModelCheckpoint(
            MODEL_SAVE_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        # Stop training early if val_loss stops improving
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce learning rate on plateau
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1
        ),
    ]

    # ── 6. Train ──────────────────────────────────────────────────────────────
    print(f"\n[STEP 6] Training for up to {EPOCHS} epochs...")
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=1
    )

    # ── 7. Plot Training Curves ───────────────────────────────────────────────
    print("\n[STEP 7] Plotting training history...")
    plot_training_history(history, save_path="static/training_curves.png")

    # ── 8. Evaluate ───────────────────────────────────────────────────────────
    print("\n[STEP 8] Evaluating on test set...")
    results, y_pred = evaluate_model(model, X_test, y_test)

    # ── 9. Visualize Predictions ──────────────────────────────────────────────
    print("\n[STEP 9] Visualizing sample predictions...")
    plot_predictions(X_test, y_test, y_pred, num_samples=5, save_path="static/predictions.png")

    # ── 10. Save Final Model ──────────────────────────────────────────────────
    print(f"\n[STEP 10] Saving model to: {MODEL_SAVE_PATH}")
    model.save(MODEL_SAVE_PATH)
    print(f"          ✅ Model saved successfully!\n")

    # ── Final Summary ─────────────────────────────────────────────────────────
    print("=" * 50)
    print("  TRAINING COMPLETE")
    print(f"  Dice Score : {results['dice']:.4f}")
    print(f"  IoU Score  : {results['iou']:.4f}")
    print(f"  Accuracy   : {results['accuracy']:.4f}")
    print(f"  Model Path : {MODEL_SAVE_PATH}")
    print("=" * 50)
    print("\nRun the Flask app:  python app.py\n")


if __name__ == "__main__":
    main()
