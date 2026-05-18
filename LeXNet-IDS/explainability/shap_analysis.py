"""
explainability/shap_analysis.py
================================
DeepSHAP integration for LeXNet.

Computes:
  - Global feature importance (mean |SHAP| per feature)
  - Class-conditional feature importance
  - Beeswarm plot (top-N features)
  - Summary bar chart

Usage:
    python explainability/shap_analysis.py \
        --model_path ./results/lexnet_model.h5 \
        --data_path  ./data/processed/test.csv \
        --output_dir ./results/figures \
        --top_n      15 \
        --bg_per_class 500
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES']  = ''

WINDOW_SIZE = 10
CLASS_NAMES = [
    'Benign', 'DDoS', 'DoS Hulk', 'DoS GoldenEye',
    'FTP Patator', 'SSH Patator', 'Web Attacks',
    'Infiltration', 'Heartbleed', 'Botnet'
]


def build_windows(X, y, window_size=10):
    """Convert flat matrix to sliding windows."""
    X_w = np.array([
        X[i:i+window_size]
        for i in range(len(X)-window_size+1)
    ], dtype=np.float32)
    y_w = y[window_size-1:]
    return X_w, y_w


def load_data(data_path, feature_list_path=None):
    """Load test CSV and return X, y, feature_names."""
    df = pd.read_csv(data_path)
    y  = df['label'].values.astype(int)
    X  = df.drop(columns=['label']).values.astype(np.float32)
    if feature_list_path and os.path.exists(feature_list_path):
        with open(feature_list_path) as f:
            feature_names = [l.strip() for l in f.readlines()]
    else:
        feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
    return X, y, feature_names


def build_background(X_w, y_w, n_per_class=500):
    """
    Build a class-balanced background dataset for DeepSHAP.

    Parameters
    ----------
    X_w         : windowed feature array (N, T, F)
    y_w         : label array (N,)
    n_per_class : samples per class in background

    Returns
    -------
    background array (n_classes * n_per_class, T, F)
    """
    backgrounds = []
    classes = np.unique(y_w)
    for cls in classes:
        idx = np.where(y_w == cls)[0]
        n   = min(n_per_class, len(idx))
        chosen = np.random.choice(idx, size=n, replace=False)
        backgrounds.append(X_w[chosen])
    return np.concatenate(backgrounds, axis=0)


def compute_shap_values(
    model: tf.keras.Model,
    X_w: np.ndarray,
    background: np.ndarray,
    n_explain: int = 2000
) -> np.ndarray:
    """
    Compute DeepSHAP values for a sample of test windows.

    Parameters
    ----------
    model      : Loaded LeXNet model
    X_w        : Test windows (N, T, F)
    background : Background dataset (B, T, F)
    n_explain  : Number of test samples to explain

    Returns
    -------
    shap_values : list of arrays, one per class,
                  each shape (n_explain, T, F)
    """
    print(f"\n  Background samples : {len(background)}")
    print(f"  Samples to explain : {n_explain}")
    print("  Running DeepSHAP (this may take several minutes) ...")

    # Sample test windows to explain
    idx = np.random.choice(len(X_w), size=min(n_explain, len(X_w)),
                           replace=False)
    X_explain = X_w[idx]

    explainer   = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(X_explain)

    return shap_values, idx


def aggregate_over_window(shap_values_cls: np.ndarray) -> np.ndarray:
    """
    Aggregate SHAP values over the time window dimension.
    shap_values_cls shape: (N, T, F) → (N, F) by mean over T.
    """
    return np.mean(np.abs(shap_values_cls), axis=1)


def plot_global_importance(
    shap_values: list,
    feature_names: list,
    top_n: int,
    output_dir: str
):
    """Bar chart of global mean |SHAP| per feature."""
    # Average over all classes
    all_abs = np.mean(
        [aggregate_over_window(sv) for sv in shap_values], axis=0
    )  # (N, F)
    mean_abs = np.mean(all_abs, axis=0)  # (F,)

    # Top N
    top_idx  = np.argsort(mean_abs)[::-1][:top_n]
    top_vals = mean_abs[top_idx]
    top_names = [feature_names[i] for i in top_idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.Blues_r(np.linspace(0.3, 0.85, top_n))
    ax.barh(range(top_n), top_vals[::-1], color=colors[::-1],
            edgecolor='white', linewidth=0.5)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_names[::-1], fontsize=8)
    ax.set_xlabel('Mean |SHAP Value|', fontsize=9)
    ax.set_title(f'Global Feature Importance — Top {top_n} Features\n(LeXNet on CIC-IDS2017)',
                 fontweight='bold')
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    path = os.path.join(output_dir, 'shap_global_importance.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Global importance plot saved → {path}")
    return top_idx, top_names, top_vals


def plot_class_importance(
    shap_values: list,
    feature_names: list,
    top_idx: list,
    output_dir: str
):
    """Heatmap of per-class mean |SHAP| for top features."""
    n_classes = len(shap_values)
    top_n     = len(top_idx)
    top_names = [feature_names[i] for i in top_idx]

    matrix = np.zeros((n_classes, top_n))
    for c in range(n_classes):
        agg = aggregate_over_window(shap_values[c])   # (N, F)
        mean_abs = np.mean(agg, axis=0)               # (F,)
        matrix[c] = mean_abs[top_idx]

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(matrix, cmap='Blues', aspect='auto')
    ax.set_xticks(range(top_n))
    ax.set_xticklabels(top_names, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(n_classes))
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    plt.colorbar(im, ax=ax, label='Mean |SHAP Value|')
    ax.set_title('Per-Class SHAP Feature Importance Heatmap',
                 fontweight='bold')
    plt.tight_layout()
    path = os.path.join(output_dir, 'shap_class_heatmap.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Class heatmap saved → {path}")


def save_shap_csv(
    shap_values: list,
    feature_names: list,
    output_dir: str
):
    """Save global mean |SHAP| values to CSV."""
    all_abs  = np.mean(
        [aggregate_over_window(sv) for sv in shap_values], axis=0
    )
    mean_abs = np.mean(all_abs, axis=0)
    df = pd.DataFrame({
        'feature':        feature_names,
        'mean_abs_shap':  mean_abs
    }).sort_values('mean_abs_shap', ascending=False)
    path = os.path.join(output_dir, 'shap_importance.csv')
    df.to_csv(path, index=False)
    print(f"  SHAP CSV saved → {path}")
    print(f"\n  Top 10 features:")
    print(df.head(10).to_string(index=False))


def run(args):
    np.random.seed(42)
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 55)
    print("  LeXNet — DeepSHAP Explainability Analysis")
    print("=" * 55)

    # Load model
    print(f"\nLoading model: {args.model_path}")
    model = tf.keras.models.load_model(args.model_path)

    # Load data
    feat_list = os.path.join(
        os.path.dirname(args.data_path), 'features.txt'
    )
    X, y, feature_names = load_data(args.data_path, feat_list)
    print(f"Test samples: {len(X):,} | Features: {len(feature_names)}")

    # Build windows
    X_w, y_w = build_windows(X, y, WINDOW_SIZE)

    # Background
    background = build_background(X_w, y_w, n_per_class=args.bg_per_class)

    # Compute SHAP
    shap_values, explain_idx = compute_shap_values(
        model, X_w, background, n_explain=args.n_explain
    )

    print("\nGenerating plots ...")

    # Global importance
    top_idx, top_names, top_vals = plot_global_importance(
        shap_values, feature_names, args.top_n, args.output_dir
    )

    # Class heatmap
    plot_class_importance(
        shap_values, feature_names, top_idx, args.output_dir
    )

    # CSV
    save_shap_csv(shap_values, feature_names, args.output_dir)

    print("\n" + "=" * 55)
    print("  SHAP analysis complete.")
    print("=" * 55)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='DeepSHAP Explainability for LeXNet'
    )
    parser.add_argument(
        '--model_path', type=str,
        default='./results/lexnet_model.h5'
    )
    parser.add_argument(
        '--data_path', type=str,
        default='./data/processed/test.csv'
    )
    parser.add_argument(
        '--output_dir', type=str,
        default='./results/figures'
    )
    parser.add_argument(
        '--top_n', type=int, default=15,
        help='Number of top features to plot'
    )
    parser.add_argument(
        '--bg_per_class', type=int, default=500,
        help='Background samples per class for DeepSHAP'
    )
    parser.add_argument(
        '--n_explain', type=int, default=2000,
        help='Test samples to compute SHAP for'
    )
    args = parser.parse_args()
    run(args)
