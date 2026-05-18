"""
training/train.py
==================
Training script for LeXNet on CIC-IDS2017.

Features:
  - Sliding window dataset construction
  - Adaptive learning rate decay
  - Early stopping
  - Class-weighted loss
  - Model checkpoint saving
  - Training curve export

Usage:
    python training/train.py \
        --data_dir ./data/processed \
        --epochs 50 \
        --batch_size 512 \
        --output_dir ./results
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add parent dir to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.lexnet import build_lexnet, get_class_weights

# ── Constants ──────────────────────────────────────────────────
WINDOW_SIZE = 10
RANDOM_SEED = 42
CLASS_NAMES = [
    'Benign', 'DDoS', 'DoS Hulk', 'DoS GoldenEye',
    'FTP Patator', 'SSH Patator', 'Web Attacks',
    'Infiltration', 'Heartbleed', 'Botnet'
]


def set_seeds(seed: int = 42):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def build_windows(X: np.ndarray, y: np.ndarray,
                  window_size: int = 10) -> tuple:
    """
    Convert flat feature matrix into sliding windows.

    Each sample (X_w[i], y_w[i]) is:
      X_w[i] = X[i : i+window_size]   shape (window_size, n_features)
      y_w[i] = y[i+window_size-1]     label of the last flow in window

    Parameters
    ----------
    X           : (N, F) feature array
    y           : (N,)   label array
    window_size : T — number of flows per window

    Returns
    -------
    X_windows : (N-T+1, T, F)
    y_windows : (N-T+1,)
    """
    n = len(X)
    X_windows = np.array([
        X[i:i + window_size]
        for i in range(n - window_size + 1)
    ], dtype=np.float32)
    y_windows = y[window_size - 1:]
    return X_windows, y_windows


def load_partition(data_dir: str, split: str) -> tuple:
    """Load a train/val/test partition and return (X, y)."""
    path = os.path.join(data_dir, f'{split}.csv')
    df = pd.read_csv(path)
    y = df['label'].values.astype(int)
    X = df.drop(columns=['label']).values.astype(np.float32)
    return X, y


def plot_curves(history, output_dir: str):
    """Save training and validation accuracy/loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(history.history['accuracy'],     label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history.history['loss'],     label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title('Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Cross-Entropy Loss')
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle('LeXNet Training Curves', fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved training curves → {save_path}")


def train(args):
    set_seeds(RANDOM_SEED)
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 55)
    print("  LeXNet — Training Script")
    print("=" * 55)

    # ── Load data ──────────────────────────────────────────────
    print("\n[1] Loading data ...")
    X_train, y_train = load_partition(args.data_dir, 'train')
    X_val,   y_val   = load_partition(args.data_dir, 'val')
    X_test,  y_test  = load_partition(args.data_dir, 'test')

    n_features = X_train.shape[1]
    print(f"  Features : {n_features}")
    print(f"  Train    : {len(X_train):,}")
    print(f"  Val      : {len(X_val):,}")
    print(f"  Test     : {len(X_test):,}")

    # ── Build windows ──────────────────────────────────────────
    print("\n[2] Building sliding windows (T=10) ...")
    X_train_w, y_train_w = build_windows(X_train, y_train, WINDOW_SIZE)
    X_val_w,   y_val_w   = build_windows(X_val,   y_val,   WINDOW_SIZE)
    X_test_w,  y_test_w  = build_windows(X_test,  y_test,  WINDOW_SIZE)

    print(f"  Train windows : {X_train_w.shape}")
    print(f"  Val   windows : {X_val_w.shape}")
    print(f"  Test  windows : {X_test_w.shape}")

    # ── Build model ────────────────────────────────────────────
    print("\n[3] Building LeXNet ...")
    model = build_lexnet(
        window_size=WINDOW_SIZE,
        n_features=n_features,
        n_classes=10
    )
    model.summary()

    # ── Class weights ──────────────────────────────────────────
    class_weights = get_class_weights(y_train_w)

    # ── Compile ────────────────────────────────────────────────
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # ── Callbacks ──────────────────────────────────────────────
    callbacks = [
        # Adaptive learning rate decay
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        # Early stopping
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        # Save best model
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(args.output_dir, 'lexnet_best.h5'),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
    ]

    # ── Train ──────────────────────────────────────────────────
    print("\n[4] Training ...")
    history = model.fit(
        X_train_w, y_train_w,
        validation_data=(X_val_w, y_val_w),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    # ── Evaluate ───────────────────────────────────────────────
    print("\n[5] Evaluating on test set ...")
    test_loss, test_acc = model.evaluate(
        X_test_w, y_test_w, verbose=0
    )
    print(f"  Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  Test Loss     : {test_loss:.4f}")

    # Detailed classification report
    from sklearn.metrics import classification_report
    y_pred = np.argmax(model.predict(X_test_w, verbose=0), axis=1)
    report = classification_report(
        y_test_w, y_pred,
        target_names=CLASS_NAMES,
        digits=4
    )
    print("\n  Classification Report:")
    print(report)

    report_path = os.path.join(args.output_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(report)

    # ── Save final model ───────────────────────────────────────
    final_path = os.path.join(args.output_dir, 'lexnet_model.h5')
    model.save(final_path)
    print(f"\n  Model saved → {final_path}")

    # ── Plot curves ────────────────────────────────────────────
    plot_curves(history, args.output_dir)

    print("\n" + "=" * 55)
    print("  Training complete.")
    print("=" * 55)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train LeXNet on CIC-IDS2017'
    )
    parser.add_argument(
        '--data_dir', type=str, default='./data/processed',
        help='Directory with train/val/test CSV files'
    )
    parser.add_argument(
        '--epochs', type=int, default=50,
        help='Maximum training epochs'
    )
    parser.add_argument(
        '--batch_size', type=int, default=512,
        help='Training batch size'
    )
    parser.add_argument(
        '--output_dir', type=str, default='./results',
        help='Directory to save model and results'
    )
    args = parser.parse_args()
    train(args)
