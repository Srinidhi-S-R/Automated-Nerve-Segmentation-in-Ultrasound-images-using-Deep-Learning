# """
# utils.py
# --------
# Utility functions for:
#   - Data loading and preprocessing
#   - Custom loss functions (Dice Loss)
#   - Evaluation metrics (Dice Score, IoU, Accuracy)
#   - Visualization helpers
# """

# import os
# import cv2
# import numpy as np
# import matplotlib.pyplot as plt
# import tensorflow as tf
# from sklearn.model_selection import train_test_split


# # ─── CONSTANTS ────────────────────────────────────────────────────────────────
# IMG_SIZE = (128, 128)
# THRESHOLD = 0.5


# # ─── DATA LOADING ─────────────────────────────────────────────────────────────

# def load_dataset(image_dir, mask_dir):
#     """
#     Loads and preprocesses images and masks from separate directories.

#     Matching strategy:
#         Files are matched by filename (same name in both folders).
#         Raises a warning if a pair is not found.

#     Args:
#         image_dir: path to folder containing ultrasound images
#         mask_dir:  path to folder containing binary mask images

#     Returns:
#         images: np.array of shape (N, 128, 128, 1), float32, normalized [0,1]
#         masks:  np.array of shape (N, 128, 128, 1), float32, binary {0,1}
#     """
#     # Collect all image filenames
#     image_files = sorted(os.listdir(image_dir))
#     mask_files  = set(os.listdir(mask_dir))

#     images, masks = [], []
#     skipped = 0

#     for fname in image_files:
#         # Skip non-image files
#         if not fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
#             continue

#         # Check that the corresponding mask exists
#         if fname not in mask_files:
#             print(f"[WARNING] No matching mask for: {fname} — skipping.")
#             skipped += 1
#             continue

#         img_path  = os.path.join(image_dir, fname)
#         base_name, ext = os.path.splitext(img_name)
#         mask_name = f"{base_name}_mask{ext}"
#         mask_path = os.path.join(mask_dir, mask_name)

#         # ── Load image (grayscale) ──
#         img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         if img is None:
#             print(f"[ERROR] Could not read image: {img_path}")
#             skipped += 1
#             continue

#         img = cv2.resize(img, IMG_SIZE)               # Resize to 128x128
#         img = img.astype(np.float32) / 255.0          # Normalize to [0,1]
#         img = np.expand_dims(img, axis=-1)             # Add channel dim → (128,128,1)

#         # ── Load mask (grayscale) ──
#         mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
#         if mask is None:
#             print(f"[ERROR] Could not read mask: {mask_path}")
#             skipped += 1
#             continue

#         mask = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)
#         mask = (mask > 127).astype(np.float32)         # Binarize: 0 or 1
#         mask = np.expand_dims(mask, axis=-1)            # (128,128,1)

#         images.append(img)
#         masks.append(mask)

#     print(f"[INFO] Loaded {len(images)} image-mask pairs. Skipped: {skipped}")

#     images = np.array(images, dtype=np.float32)
#     masks  = np.array(masks,  dtype=np.float32)
#     return images, masks


# def split_dataset(images, masks, test_size=0.2, seed=42):
#     """
#     Splits dataset into train and test sets (80/20 by default).

#     Args:
#         images, masks: numpy arrays
#         test_size: fraction for test split
#         seed: random seed for reproducibility

#     Returns:
#         X_train, X_test, y_train, y_test
#     """
#     return train_test_split(
#         images, masks,
#         test_size=test_size,
#         random_state=seed
#     )


# # ─── LOSS FUNCTIONS ───────────────────────────────────────────────────────────

# def dice_loss(y_true, y_pred, smooth=1e-6):
#     """
#     Dice Loss = 1 - Dice Coefficient.
#     Penalizes poor overlap between predicted and ground-truth masks.
#     """
#     y_true_f = tf.keras.backend.flatten(y_true)
#     y_pred_f = tf.keras.backend.flatten(y_pred)
#     intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
#     dice = (2.0 * intersection + smooth) / (
#         tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth
#     )
#     return 1.0 - dice


# def combined_loss(y_true, y_pred):
#     """
#     Combined Loss = Binary Crossentropy + Dice Loss.
#     BCE handles pixel-level accuracy; Dice handles overlap quality.
#     """
#     bce  = tf.keras.losses.binary_crossentropy(y_true, y_pred)
#     dloss = dice_loss(y_true, y_pred)
#     return bce + dloss


# # ─── EVALUATION METRICS ───────────────────────────────────────────────────────

# def dice_score(y_true, y_pred, threshold=THRESHOLD, smooth=1e-6):
#     """
#     Dice Coefficient (F1 Score for segmentation).
#     Range: [0, 1]. Higher is better.
#     """
#     y_pred_bin = (y_pred > threshold).astype(np.float32)
#     intersection = np.sum(y_true * y_pred_bin)
#     return (2.0 * intersection + smooth) / (np.sum(y_true) + np.sum(y_pred_bin) + smooth)


# def iou_score(y_true, y_pred, threshold=THRESHOLD, smooth=1e-6):
#     """
#     Intersection over Union (Jaccard Index).
#     Range: [0, 1]. Higher is better.
#     """
#     y_pred_bin = (y_pred > threshold).astype(np.float32)
#     intersection = np.sum(y_true * y_pred_bin)
#     union = np.sum(y_true) + np.sum(y_pred_bin) - intersection
#     return (intersection + smooth) / (union + smooth)


# def pixel_accuracy(y_true, y_pred, threshold=THRESHOLD):
#     """
#     Pixel-wise accuracy: fraction of correctly classified pixels.
#     """
#     y_pred_bin = (y_pred > threshold).astype(np.float32)
#     correct = np.sum(y_true == y_pred_bin)
#     return correct / y_true.size


# def evaluate_model(model, X_test, y_test):
#     """
#     Evaluates the model on the test set and prints metrics.

#     Returns:
#         dict with 'dice', 'iou', 'accuracy'
#     """
#     y_pred = model.predict(X_test, verbose=0)

#     dice_scores = []
#     iou_scores  = []
#     acc_scores  = []

#     for i in range(len(X_test)):
#         dice_scores.append(dice_score(y_test[i], y_pred[i]))
#         iou_scores.append(iou_score(y_test[i], y_pred[i]))
#         acc_scores.append(pixel_accuracy(y_test[i], y_pred[i]))

#     results = {
#         "dice":     np.mean(dice_scores),
#         "iou":      np.mean(iou_scores),
#         "accuracy": np.mean(acc_scores),
#     }

#     print("\n" + "="*45)
#     print("         EVALUATION RESULTS (Test Set)")
#     print("="*45)
#     print(f"  Dice Score : {results['dice']:.4f}")
#     print(f"  IoU Score  : {results['iou']:.4f}")
#     print(f"  Accuracy   : {results['accuracy']:.4f}")
#     print("="*45 + "\n")

#     return results, y_pred


# # ─── VISUALIZATION ────────────────────────────────────────────────────────────

# def plot_training_history(history, save_path="static/training_curves.png"):
#     """
#     Plots and saves loss and accuracy curves from training history.
#     """
#     fig, axes = plt.subplots(1, 2, figsize=(14, 5))
#     fig.suptitle("Training History", fontsize=16, fontweight="bold")

#     # Loss
#     axes[0].plot(history.history["loss"],     label="Train Loss",      color="#e74c3c", linewidth=2)
#     axes[0].plot(history.history["val_loss"], label="Validation Loss", color="#3498db", linewidth=2, linestyle="--")
#     axes[0].set_title("Loss")
#     axes[0].set_xlabel("Epoch")
#     axes[0].set_ylabel("Loss")
#     axes[0].legend()
#     axes[0].grid(True, alpha=0.3)

#     # Accuracy
#     acc_key = "accuracy" if "accuracy" in history.history else "acc"
#     val_acc_key = "val_accuracy" if "val_accuracy" in history.history else "val_acc"
#     axes[1].plot(history.history[acc_key],     label="Train Accuracy",      color="#2ecc71", linewidth=2)
#     axes[1].plot(history.history[val_acc_key], label="Validation Accuracy", color="#f39c12", linewidth=2, linestyle="--")
#     axes[1].set_title("Accuracy")
#     axes[1].set_xlabel("Epoch")
#     axes[1].set_ylabel("Accuracy")
#     axes[1].legend()
#     axes[1].grid(True, alpha=0.3)

#     plt.tight_layout()
#     os.makedirs(os.path.dirname(save_path), exist_ok=True)
#     plt.savefig(save_path, dpi=150, bbox_inches="tight")
#     plt.show()
#     print(f"[INFO] Training curves saved to: {save_path}")


# def plot_predictions(X_test, y_test, y_pred, num_samples=5, save_path="static/predictions.png"):
#     """
#     Visualizes original image, ground-truth mask, and predicted mask side by side.
#     Also shows an overlay (predicted mask in red over the image).

#     Args:
#         X_test, y_test: test inputs and ground truths
#         y_pred:         model predictions (raw probabilities)
#         num_samples:    how many examples to display
#     """
#     num_samples = min(num_samples, len(X_test))
#     fig, axes = plt.subplots(num_samples, 4, figsize=(16, num_samples * 4))
#     fig.suptitle("Sample Predictions", fontsize=16, fontweight="bold", y=1.01)

#     col_titles = ["Original Image", "Ground Truth Mask", "Predicted Mask", "Overlay (Nerve in Red)"]
#     for ax, title in zip(axes[0], col_titles):
#         ax.set_title(title, fontsize=12, fontweight="bold")

#     for i in range(num_samples):
#         img  = X_test[i, :, :, 0]          # (128, 128)
#         gt   = y_test[i, :, :, 0]          # (128, 128)
#         pred = (y_pred[i, :, :, 0] > THRESHOLD).astype(np.float32)

#         # Overlay: RGB image with red mask
#         img_rgb = np.stack([img, img, img], axis=-1)
#         overlay = img_rgb.copy()
#         overlay[pred == 1, 0] = 1.0   # Red channel
#         overlay[pred == 1, 1] *= 0.3  # Dim green
#         overlay[pred == 1, 2] *= 0.3  # Dim blue

#         axes[i][0].imshow(img,     cmap="gray")
#         axes[i][1].imshow(gt,      cmap="gray")
#         axes[i][2].imshow(pred,    cmap="gray")
#         axes[i][3].imshow(overlay)

#         for ax in axes[i]:
#             ax.axis("off")

#     plt.tight_layout()
#     os.makedirs(os.path.dirname(save_path), exist_ok=True)
#     plt.savefig(save_path, dpi=150, bbox_inches="tight")
#     plt.show()
#     print(f"[INFO] Prediction samples saved to: {save_path}")


# def create_overlay(image_np, mask_np, alpha=0.45):
#     """
#     Creates an RGB overlay image with the predicted mask highlighted in red.

#     Args:
#         image_np: (H, W) float32 grayscale image, normalized [0,1]
#         mask_np:  (H, W) float32 binary mask {0, 1}
#         alpha:    blend factor for the red overlay

#     Returns:
#         overlay: (H, W, 3) uint8 RGB image
#     """
#     # Convert grayscale to RGB
#     img_uint8 = (image_np * 255).astype(np.uint8)
#     rgb = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2RGB)

#     # Create red overlay
#     red_layer = np.zeros_like(rgb)
#     red_layer[:, :, 0] = 255  # Pure red

#     # Apply red only where mask == 1
#     mask_3ch = np.stack([mask_np, mask_np, mask_np], axis=-1).astype(np.uint8)
#     blended  = cv2.addWeighted(rgb, 1.0, red_layer, alpha, 0)
#     overlay  = np.where(mask_3ch == 1, blended, rgb)

#     return overlay.astype(np.uint8)


"""
utils.py
--------
Utility functions for:
  - Data loading and preprocessing
  - Custom loss functions (Dice Loss)
  - Evaluation metrics (Dice Score, IoU, Accuracy)
  - Visualization helpers
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split


IMG_SIZE = (128, 128)
THRESHOLD = 0.5


def load_dataset(image_dir, mask_dir):
    """
    Loads and preprocesses images and masks from separate directories.

    Expected naming:
        image:  7_34.tif
        mask:   7_34_mask.tif

    Returns:
        images: np.array of shape (N, 128, 128, 1), float32, normalized [0,1]
        masks:  np.array of shape (N, 128, 128, 1), float32, binary {0,1}
    """
    image_files = sorted(os.listdir(image_dir))

    images, masks = [], []
    skipped = 0

    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

    for fname in image_files:
        if not fname.lower().endswith(valid_exts):
            continue

        img_path = os.path.join(image_dir, fname)

        # image: 7_34.tif  -> mask: 7_34_mask.tif
        base_name, ext = os.path.splitext(fname)
        mask_name = f"{base_name}_mask{ext}"
        mask_path = os.path.join(mask_dir, mask_name)

        if not os.path.exists(mask_path):
            print(f"[WARNING] No matching mask for: {fname} — skipping.")
            skipped += 1
            continue

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f"[ERROR] Could not read image: {img_path}")
            skipped += 1
            continue

        if mask is None:
            print(f"[ERROR] Could not read mask: {mask_path}")
            skipped += 1
            continue

        img = cv2.resize(img, IMG_SIZE)
        mask = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)

        img = img.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)

        img = np.expand_dims(img, axis=-1)
        mask = np.expand_dims(mask, axis=-1)

        images.append(img)
        masks.append(mask)

    print(f"[INFO] Loaded {len(images)} image-mask pairs. Skipped: {skipped}")

    images = np.array(images, dtype=np.float32)
    masks = np.array(masks, dtype=np.float32)
    return images, masks


def split_dataset(images, masks, test_size=0.2, seed=42):
    return train_test_split(
        images, masks,
        test_size=test_size,
        random_state=seed
    )


def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    dice = (2.0 * intersection + smooth) / (
        tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth
    )
    return 1.0 - dice


def combined_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    dloss = dice_loss(y_true, y_pred)
    return bce + dloss


def dice_score(y_true, y_pred, threshold=THRESHOLD, smooth=1e-6):
    y_pred_bin = (y_pred > threshold).astype(np.float32)
    intersection = np.sum(y_true * y_pred_bin)
    return (2.0 * intersection + smooth) / (np.sum(y_true) + np.sum(y_pred_bin) + smooth)


def iou_score(y_true, y_pred, threshold=THRESHOLD, smooth=1e-6):
    y_pred_bin = (y_pred > threshold).astype(np.float32)
    intersection = np.sum(y_true * y_pred_bin)
    union = np.sum(y_true) + np.sum(y_pred_bin) - intersection
    return (intersection + smooth) / (union + smooth)


def pixel_accuracy(y_true, y_pred, threshold=THRESHOLD):
    y_pred_bin = (y_pred > threshold).astype(np.float32)
    correct = np.sum(y_true == y_pred_bin)
    return correct / y_true.size


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test, verbose=0)

    dice_scores = []
    iou_scores = []
    acc_scores = []

    for i in range(len(X_test)):
        dice_scores.append(dice_score(y_test[i], y_pred[i]))
        iou_scores.append(iou_score(y_test[i], y_pred[i]))
        acc_scores.append(pixel_accuracy(y_test[i], y_pred[i]))

    results = {
        "dice": np.mean(dice_scores),
        "iou": np.mean(iou_scores),
        "accuracy": np.mean(acc_scores),
    }

    print("\n" + "=" * 45)
    print("         EVALUATION RESULTS (Test Set)")
    print("=" * 45)
    print(f"  Dice Score : {results['dice']:.4f}")
    print(f"  IoU Score  : {results['iou']:.4f}")
    print(f"  Accuracy   : {results['accuracy']:.4f}")
    print("=" * 45 + "\n")

    return results, y_pred


def plot_training_history(history, save_path="static/training_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=16, fontweight="bold")

    axes[0].plot(history.history["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(history.history["val_loss"], label="Validation Loss", linewidth=2, linestyle="--")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    acc_key = "accuracy" if "accuracy" in history.history else "acc"
    val_acc_key = "val_accuracy" if "val_accuracy" in history.history else "val_acc"
    axes[1].plot(history.history[acc_key], label="Train Accuracy", linewidth=2)
    axes[1].plot(history.history[val_acc_key], label="Validation Accuracy", linewidth=2, linestyle="--")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"[INFO] Training curves saved to: {save_path}")


def plot_predictions(X_test, y_test, y_pred, num_samples=5, save_path="static/predictions.png"):
    num_samples = min(num_samples, len(X_test))
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, num_samples * 4))

    if num_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    fig.suptitle("Sample Predictions", fontsize=16, fontweight="bold", y=1.01)

    col_titles = ["Original Image", "Ground Truth Mask", "Predicted Mask", "Overlay (Nerve in Red)"]
    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, fontsize=12, fontweight="bold")

    for i in range(num_samples):
        img = X_test[i, :, :, 0]
        gt = y_test[i, :, :, 0]
        pred = (y_pred[i, :, :, 0] > THRESHOLD).astype(np.float32)

        img_rgb = np.stack([img, img, img], axis=-1)
        overlay = img_rgb.copy()
        overlay[pred == 1, 0] = 1.0
        overlay[pred == 1, 1] *= 0.3
        overlay[pred == 1, 2] *= 0.3

        axes[i][0].imshow(img, cmap="gray")
        axes[i][1].imshow(gt, cmap="gray")
        axes[i][2].imshow(pred, cmap="gray")
        axes[i][3].imshow(overlay)

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"[INFO] Prediction samples saved to: {save_path}")


def create_overlay(image_np, mask_np, alpha=0.45):
    img_uint8 = (image_np * 255).astype(np.uint8)
    rgb = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2RGB)

    red_layer = np.zeros_like(rgb)
    red_layer[:, :, 0] = 255

    mask_3ch = np.stack([mask_np, mask_np, mask_np], axis=-1).astype(np.uint8)
    blended = cv2.addWeighted(rgb, 1.0, red_layer, alpha, 0)
    overlay = np.where(mask_3ch == 1, blended, rgb)

    return overlay.astype(np.uint8)