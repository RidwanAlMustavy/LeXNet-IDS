"""
inference/realtime_window.py
=============================
Sliding window real-time inference simulation for LeXNet.

Simulates online IDS deployment:
  - Maintains a circular buffer of T=10 flow vectors
  - Produces one prediction per new flow arrival
  - Measures per-sample wall-clock inference latency

Usage:
    python inference/realtime_window.py \
        --model_path ./results/lexnet_model.h5 \
        --data_path  ./data/processed/test.csv \
        --n_samples  10000
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from collections import deque

# Suppress TF info logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# Disable GPU to simulate CPU-only edge hardware
os.environ['CUDA_VISIBLE_DEVICES'] = ''

WINDOW_SIZE = 10
WARMUP_STEPS = 200

CLASS_NAMES = [
    'Benign', 'DDoS', 'DoS Hulk', 'DoS GoldenEye',
    'FTP Patator', 'SSH Patator', 'Web Attacks',
    'Infiltration', 'Heartbleed', 'Botnet'
]


def load_model(model_path: str) -> tf.keras.Model:
    """Load a saved LeXNet model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run training/train.py first."
        )
    print(f"Loading model from {model_path} ...")
    model = tf.keras.models.load_model(model_path)
    print("  Model loaded successfully.")
    return model


def sliding_window_inference(
    model: tf.keras.Model,
    X: np.ndarray,
    y_true: np.ndarray,
    window_size: int   = WINDOW_SIZE,
    n_samples:   int   = 10_000,
    warmup:      int   = WARMUP_STEPS,
) -> dict:
    """
    Run sliding window inference and measure latency.

    Parameters
    ----------
    model       : Loaded LeXNet model
    X           : Feature matrix (N, F)
    y_true      : Ground truth labels (N,)
    window_size : Circular buffer size T
    n_samples   : Number of windows to process
    warmup      : Warm-up windows to discard from timing

    Returns
    -------
    dict with predictions, latencies, and accuracy
    """

    n_features = X.shape[1]
    buffer = deque(maxlen=window_size)

    # Pre-fill buffer with first window_size rows
    for i in range(window_size):
        buffer.append(X[i])

    latencies  = []
    predictions = []
    true_labels = []

    total = min(n_samples + warmup, len(X) - window_size)
    print(f"\nRunning sliding window inference on {total} samples ...")
    print(f"  Window size : {window_size}")
    print(f"  Warmup      : {warmup} steps (discarded from timing)")
    print(f"  Hardware    : CPU only (GPU disabled)\n")

    for step in range(total):
        # Prepare window
        window = np.array(buffer, dtype=np.float32)  # (T, F)
        window_batch = window[np.newaxis, ...]        # (1, T, F)

        # Measure wall-clock time
        t_start = time.perf_counter()
        logits  = model(window_batch, training=False)
        pred    = int(np.argmax(logits.numpy(), axis=1)[0])
        t_end   = time.perf_counter()

        latency_ms = (t_end - t_start) * 1000.0

        if step >= warmup:
            latencies.append(latency_ms)
            predictions.append(pred)
            true_labels.append(
                int(y_true[step + window_size - 1])
            )

        # Advance buffer
        next_idx = step + window_size
        if next_idx < len(X):
            buffer.append(X[next_idx])

        # Progress
        if (step + 1) % 2000 == 0:
            done = step + 1
            pct  = done / total * 100
            print(f"  Step {done:>6,} / {total:,}  ({pct:.1f}%)")

    latencies  = np.array(latencies)
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)

    accuracy = np.mean(predictions == true_labels) * 100

    results = {
        'n_samples'   : len(latencies),
        'accuracy_pct': accuracy,
        'latency_mean': np.mean(latencies),
        'latency_std' : np.std(latencies),
        'latency_p50' : np.percentile(latencies, 50),
        'latency_p95' : np.percentile(latencies, 95),
        'latency_p99' : np.percentile(latencies, 99),
        'latency_max' : np.max(latencies),
        'predictions' : predictions,
        'true_labels' : true_labels,
        'latencies'   : latencies,
    }
    return results


def print_results(results: dict):
    """Print a formatted latency and accuracy summary."""
    print("\n" + "=" * 50)
    print("  LeXNet Real-Time Inference Results")
    print("=" * 50)
    print(f"  Samples evaluated : {results['n_samples']:,}")
    print(f"  Accuracy          : {results['accuracy_pct']:.2f}%")
    print(f"  ─────────────────────────────────")
    print(f"  Latency (mean)    : {results['latency_mean']:.2f} ms")
    print(f"  Latency (std)     : {results['latency_std']:.2f} ms")
    print(f"  Latency (P50)     : {results['latency_p50']:.2f} ms")
    print(f"  Latency (P95)     : {results['latency_p95']:.2f} ms")
    print(f"  Latency (P99)     : {results['latency_p99']:.2f} ms")
    print(f"  Latency (max)     : {results['latency_max']:.2f} ms")
    print("=" * 50)

    threshold = 5.0
    pct_within = np.mean(results['latencies'] < threshold) * 100
    print(f"\n  {pct_within:.1f}% of samples under {threshold} ms real-time threshold")


def save_latency_plot(results: dict, output_dir: str):
    """Save a latency distribution histogram."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(results['latencies'], bins=60, color='#1565C0',
            edgecolor='white', linewidth=0.4, alpha=0.85)
    ax.axvline(results['latency_mean'], color='red',
               linestyle='--', lw=1.5,
               label=f"Mean = {results['latency_mean']:.2f} ms")
    ax.axvline(5.0, color='orange', linestyle='--', lw=1.2,
               label='5 ms threshold')
    ax.set_xlabel('Inference Latency (ms)')
    ax.set_ylabel('Count')
    ax.set_title('LeXNet Per-Sample CPU Inference Latency')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, 'latency_distribution.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Latency plot saved → {path}")


def run(args):
    # Load model
    model = load_model(args.model_path)

    # Load test data
    print(f"\nLoading test data from {args.data_path} ...")
    df = pd.read_csv(args.data_path)
    y  = df['label'].values.astype(int)
    X  = df.drop(columns=['label']).values.astype(np.float32)
    print(f"  Loaded {len(X):,} rows, {X.shape[1]} features")

    # Run inference
    results = sliding_window_inference(
        model, X, y,
        window_size=WINDOW_SIZE,
        n_samples=args.n_samples,
        warmup=WARMUP_STEPS
    )

    # Print results
    print_results(results)

    # Save plot
    output_dir = os.path.dirname(args.model_path)
    save_latency_plot(results, os.path.join(output_dir, 'figures'))

    # Save CSV log
    log_df = pd.DataFrame({
        'predicted' : results['predictions'],
        'true'      : results['true_labels'],
        'latency_ms': results['latencies'],
    })
    log_path = os.path.join(output_dir, 'inference_log.csv')
    log_df.to_csv(log_path, index=False)
    print(f"  Inference log saved → {log_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='LeXNet Sliding Window Real-Time Inference'
    )
    parser.add_argument(
        '--model_path', type=str,
        default='./results/lexnet_model.h5',
        help='Path to saved LeXNet model (.h5)'
    )
    parser.add_argument(
        '--data_path', type=str,
        default='./data/processed/test.csv',
        help='Path to test CSV file'
    )
    parser.add_argument(
        '--n_samples', type=int, default=10_000,
        help='Number of windows to process (after warmup)'
    )
    args = parser.parse_args()
    run(args)
