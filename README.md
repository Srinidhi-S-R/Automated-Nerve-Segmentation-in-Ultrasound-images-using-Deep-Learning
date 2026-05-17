# NeuroSeg — Automated Nerve Segmentation in Ultrasound Images

Final-year deep learning project using U-Net for binary segmentation of nerve
structures in ultrasound scans. Includes a real-time Flask web demo.

---

## Project Structure

```
project/
├── train.py              ← Full training pipeline
├── model.py              ← U-Net architecture
├── utils.py              ← Data loading, loss, metrics, visualization
├── app.py                ← Flask real-time demo
├── requirements.txt      ← Python dependencies
├── model.h5              ← Saved model (generated after training)
├── dataset/
│   ├── image/            ← Ultrasound input images
│   └── mask/             ← Binary segmentation masks
├── templates/
│   └── index.html        ← Web UI
└── static/               ← Saved plots + uploads
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Place your dataset

```
dataset/
  image/   ← put ultrasound images here (PNG/JPG)
  mask/    ← put matching binary masks here (same filenames)
```

> Files must share the **same filename** across both folders.
> Example: `image/case001.png` ↔ `mask/case001.png`

---

## Training

```bash
python train.py
```

This will:
- Load and preprocess all image-mask pairs
- Build and compile the U-Net
- Train with BCE + Dice loss for up to 30 epochs (early stopping)
- Save the best model as `model.h5`
- Print Dice, IoU, and Accuracy on the test set
- Save training curves → `static/training_curves.png`
- Save prediction samples → `static/predictions.png`

---

## Real-Time Flask Demo

```bash
python app.py
```

Open your browser at: **http://localhost:5000**

- Upload any ultrasound image (PNG/JPG/BMP/TIFF)
- Get instant segmentation results:
  - Original image
  - Binary predicted mask
  - Red overlay highlighting nerve region
  - Confidence and nerve area statistics

---

## Model Architecture (U-Net)

```
Input (128×128×1)
  │
  ├─ Encoder Block 1: 64 filters  → skip₁ + pool₁ (64×64)
  ├─ Encoder Block 2: 128 filters → skip₂ + pool₂ (32×32)
  ├─ Encoder Block 3: 256 filters → skip₃ + pool₃ (16×16)
  ├─ Encoder Block 4: 512 filters → skip₄ + pool₄ (8×8)
  │
  ├─ Bottleneck: 1024 filters (8×8)
  │
  ├─ Decoder Block 1: 512 filters + skip₄ → (16×16)
  ├─ Decoder Block 2: 256 filters + skip₃ → (32×32)
  ├─ Decoder Block 3: 128 filters + skip₂ → (64×64)
  ├─ Decoder Block 4:  64 filters + skip₁ → (128×128)
  │
Output: Conv2D(1, 1×1) + Sigmoid → Binary mask (128×128×1)
```

---

## Loss Function

**Combined Loss = Binary Crossentropy + Dice Loss**

- BCE handles pixel-level classification
- Dice Loss maximises mask overlap quality

---

## Evaluation Metrics

| Metric         | Description                            |
|----------------|----------------------------------------|
| Dice Score     | 2×(TP) / (2×TP + FP + FN)            |
| IoU Score      | TP / (TP + FP + FN) — Jaccard Index   |
| Pixel Accuracy | Correctly classified pixels / total    |

---

## Tips for Better Results

- Use at least 200–500 image-mask pairs for decent performance
- Augment data (flip, rotate, brightness) for small datasets
- Increase epochs to 50–100 for deeper training
- For GPU training: ensure CUDA + cuDNN matches your TensorFlow version

---

*Built with TensorFlow / Keras · OpenCV · Flask*
