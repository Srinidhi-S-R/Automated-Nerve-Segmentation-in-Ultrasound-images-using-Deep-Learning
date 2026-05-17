"""
model.py
--------
U-Net architecture built from scratch using TensorFlow/Keras.
Designed for binary segmentation of nerve structures in ultrasound images.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


def conv_block(x, filters, kernel_size=3, padding="same", activation="relu"):
    """
    Two consecutive Conv2D + BatchNorm + Activation layers.
    This is the core building block of U-Net.
    """
    x = layers.Conv2D(filters, kernel_size, padding=padding)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation(activation)(x)

    x = layers.Conv2D(filters, kernel_size, padding=padding)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation(activation)(x)

    return x


def encoder_block(x, filters):
    """
    Encoder (downsampling) block:
    - Applies conv_block to extract features
    - MaxPooling to reduce spatial dimensions
    Returns both the skip connection and the pooled output
    """
    skip = conv_block(x, filters)          # Save for skip connection
    pool = layers.MaxPooling2D((2, 2))(skip)  # Downsample
    return skip, pool


def decoder_block(x, skip, filters):
    """
    Decoder (upsampling) block:
    - UpSampling2D to restore spatial dimensions
    - Concatenate with skip connection from encoder
    - Apply conv_block
    """
    x = layers.UpSampling2D((2, 2))(x)          # Upsample
    x = layers.Concatenate()([x, skip])           # Skip connection
    x = conv_block(x, filters)                    # Feature extraction
    return x


def build_unet(input_shape=(128, 128, 1), num_classes=1):
    """
    Builds the full U-Net model.

    Architecture:
        Encoder: 4 levels of downsampling (64 → 128 → 256 → 512 filters)
        Bottleneck: 1024 filters
        Decoder: 4 levels of upsampling (512 → 256 → 128 → 64 filters)
        Output: 1x1 Conv with sigmoid activation for binary mask

    Args:
        input_shape: tuple (H, W, C) — e.g., (128, 128, 1) for grayscale
        num_classes: 1 for binary segmentation

    Returns:
        Keras Model
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # ─── ENCODER (Contracting Path) ──────────────────────────────────────────
    s1, p1 = encoder_block(inputs, 64)    # 128x128 → 64x64
    s2, p2 = encoder_block(p1, 128)       # 64x64  → 32x32
    s3, p3 = encoder_block(p2, 256)       # 32x32  → 16x16
    s4, p4 = encoder_block(p3, 512)       # 16x16  → 8x8

    # ─── BOTTLENECK ──────────────────────────────────────────────────────────
    b = conv_block(p4, 1024)              # 8x8, 1024 filters

    # ─── DECODER (Expanding Path) ────────────────────────────────────────────
    d1 = decoder_block(b, s4, 512)        # 8x8   → 16x16
    d2 = decoder_block(d1, s3, 256)       # 16x16 → 32x32
    d3 = decoder_block(d2, s2, 128)       # 32x32 → 64x64
    d4 = decoder_block(d3, s1, 64)        # 64x64 → 128x128

    # ─── OUTPUT LAYER ────────────────────────────────────────────────────────
    outputs = layers.Conv2D(
        num_classes, (1, 1),
        activation="sigmoid",
        name="output_mask"
    )(d4)

    model = Model(inputs, outputs, name="UNet_NerveSegmentation")
    return model


if __name__ == "__main__":
    # Quick sanity check — print model summary
    model = build_unet(input_shape=(128, 128, 1))
    model.summary()
