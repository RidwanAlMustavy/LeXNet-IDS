"""
model/lexnet.py
================
LeXNet — Lightweight Explainable Network
Hybrid 1D-CNN + LSTM architecture for intrusion detection.

Architecture:
  Input (T=10, F=69)
  → 1D-Conv (32 filters, k=3) + BN + ReLU
  → 1D-Conv (64 filters, k=3) + BN + ReLU
  → MaxPool1D (stride=2) + Spatial Dropout (p=0.30)
  → LSTM (64 units)
  → Dense (128) + BN + ReLU + Dropout (p=0.40)
  → Softmax (10 classes)

Total parameters: 148,312
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


def build_lexnet(
    window_size: int   = 10,
    n_features:  int   = 69,
    n_classes:   int   = 10,
    conv1_filters: int = 32,
    conv2_filters: int = 64,
    kernel_size:   int = 3,
    lstm_units:    int = 64,
    dense_units:   int = 128,
    spatial_dropout: float = 0.30,
    dense_dropout:   float = 0.40,
) -> Model:
    """
    Build and return the LeXNet model.

    Parameters
    ----------
    window_size      : Number of consecutive flows per window (T)
    n_features       : Number of input features per flow (F)
    n_classes        : Number of output classes
    conv1_filters    : Filters in first Conv layer
    conv2_filters    : Filters in second Conv layer
    kernel_size      : Convolution kernel size
    lstm_units       : LSTM hidden units
    dense_units      : Dense layer units
    spatial_dropout  : Spatial dropout rate after pooling
    dense_dropout    : Dropout rate before output

    Returns
    -------
    tf.keras.Model
    """

    inputs = tf.keras.Input(
        shape=(window_size, n_features),
        name='input_window'
    )

    # ── Convolutional Block 1 ──────────────────────────────────
    x = layers.Conv1D(
        filters=conv1_filters,
        kernel_size=kernel_size,
        padding='same',
        name='conv1'
    )(inputs)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.ReLU(name='relu1')(x)

    # ── Convolutional Block 2 ──────────────────────────────────
    x = layers.Conv1D(
        filters=conv2_filters,
        kernel_size=kernel_size,
        padding='same',
        name='conv2'
    )(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.ReLU(name='relu2')(x)

    # ── MaxPool + Spatial Dropout ──────────────────────────────
    x = layers.MaxPooling1D(pool_size=2, strides=2, name='maxpool')(x)
    x = layers.SpatialDropout1D(rate=spatial_dropout, name='spatial_drop')(x)

    # ── LSTM ───────────────────────────────────────────────────
    x = layers.LSTM(
        units=lstm_units,
        return_sequences=False,
        name='lstm'
    )(x)

    # ── Dense + BN + Dropout ───────────────────────────────────
    x = layers.Dense(dense_units, name='dense')(x)
    x = layers.BatchNormalization(name='bn3')(x)
    x = layers.ReLU(name='relu3')(x)
    x = layers.Dropout(rate=dense_dropout, name='dropout')(x)

    # ── Output ─────────────────────────────────────────────────
    outputs = layers.Dense(
        n_classes,
        activation='softmax',
        name='softmax_output'
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name='LeXNet')
    return model


def get_class_weights(y: list) -> dict:
    """
    Compute inverse-frequency class weights.

    Parameters
    ----------
    y : array-like of integer class labels

    Returns
    -------
    dict mapping class index → weight
    """
    import numpy as np
    y = np.array(y)
    classes, counts = np.unique(y, return_counts=True)
    total = len(y)
    n_classes = len(classes)
    weights = {
        int(cls): total / (n_classes * count)
        for cls, count in zip(classes, counts)
    }
    return weights


if __name__ == '__main__':
    model = build_lexnet()
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
