"""
preprocessing/preprocess.py
============================
Full five-stage preprocessing pipeline for CIC-IDS2017.

Stages:
  1. Artifact Removal  — Inf/NaN handling
  2. Deduplication     — Remove exact duplicate rows
  3. Feature Selection — Variance + correlation filtering
  4. Normalization     — Robust scaling (median/IQR)
  5. Resampling        — Undersample majority, SMOTE minority

Usage:
    python preprocessing/preprocess.py \
        --input_dir ./data/raw \
        --output_dir ./data/processed
"""

import os
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

# ── Label mapping ──────────────────────────────────────────────
LABEL_MAP = {
    'BENIGN':               0,
    'DDoS':                 1,
    'DoS Hulk':             2,
    'DoS GoldenEye':        3,
    'FTP-Patator':          4,
    'SSH-Patator':          5,
    'Web Attack  Brute Force': 6,
    'Web Attack  XSS':      6,
    'Web Attack  Sql Injection': 6,
    'Infiltration':         7,
    'Heartbleed':           8,
    'Bot':                  9,
}

CLASS_NAMES = [
    'Benign', 'DDoS', 'DoS Hulk', 'DoS GoldenEye',
    'FTP Patator', 'SSH Patator', 'Web Attacks',
    'Infiltration', 'Heartbleed', 'Botnet'
]

# Resampling targets
UNDERSAMPLE_CEILING = 200_000   # max per majority class
SMOTE_TARGET        = 5_000     # min per minority class
SMOTE_THRESHOLD     = 2_000     # classes below this get SMOTE


def load_raw_csvs(input_dir: str) -> pd.DataFrame:
    """Load and concatenate all daily CSV files."""
    csv_files = [
        f for f in os.listdir(input_dir)
        if f.endswith('.csv')
    ]
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {input_dir}. "
            "Please download CIC-IDS2017 first — see data/README.md"
        )

    dfs = []
    for fname in sorted(csv_files):
        path = os.path.join(input_dir, fname)
        print(f"  Loading {fname} ...")
        df = pd.read_csv(path, encoding='utf-8', low_memory=False)
        df.columns = df.columns.str.strip()
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal rows loaded: {len(combined):,}")
    return combined


def stage1_artifact_removal(df: pd.DataFrame) -> pd.DataFrame:
    """Replace Inf with 99th-pct; impute NaN with column median.
    Drop columns with >30% Inf/NaN incidence.
    """
    print("\n[Stage 1] Artifact Removal ...")
    label_col = ' Label' if ' Label' in df.columns else 'Label'

    # Separate label
    labels = df[label_col].copy()
    df = df.drop(columns=[label_col])

    # Convert all to numeric
    df = df.apply(pd.to_numeric, errors='coerce')

    # Replace Inf
    inf_mask = np.isinf(df)
    for col in df.columns:
        if inf_mask[col].any():
            p99 = df[col].replace([np.inf, -np.inf], np.nan).quantile(0.99)
            df[col] = df[col].replace([np.inf, -np.inf], p99)

    # Drop high-missing columns
    nan_rate = df.isna().mean()
    drop_cols = nan_rate[nan_rate > 0.30].index.tolist()
    if drop_cols:
        print(f"  Dropping {len(drop_cols)} high-NaN columns: {drop_cols}")
        df = df.drop(columns=drop_cols)

    # Impute remaining NaN
    for col in df.columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    df[label_col] = labels
    print(f"  Remaining columns: {len(df.columns)}")
    return df


def stage2_deduplication(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows."""
    print("\n[Stage 2] Deduplication ...")
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"  Removed {before - after:,} duplicates. Remaining: {after:,}")
    return df


def stage3_feature_selection(
    df: pd.DataFrame,
    label_col: str = ' Label'
) -> pd.DataFrame:
    """Remove near-zero-variance and highly correlated features."""
    print("\n[Stage 3] Feature Selection ...")

    if label_col not in df.columns:
        label_col = 'Label'

    labels = df[label_col].copy()
    X = df.drop(columns=[label_col])

    # Near-zero variance
    var = X.var()
    low_var_cols = var[var < 1e-6].index.tolist()
    if low_var_cols:
        print(f"  Dropping {len(low_var_cols)} near-zero-variance cols")
        X = X.drop(columns=low_var_cols)

    # Correlation filtering
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    drop_corr = [
        col for col in upper.columns
        if any(upper[col] > 0.97)
    ]
    if drop_corr:
        print(f"  Dropping {len(drop_corr)} highly correlated cols")
        X = X.drop(columns=drop_corr)

    print(f"  Final feature count: {X.shape[1]}")
    X[label_col] = labels.values
    return X


def stage4_normalize(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_cols: list
) -> tuple:
    """Robust scaling fitted on training partition only."""
    print("\n[Stage 4] Normalization (RobustScaler) ...")
    scaler = RobustScaler()
    X_train[feature_cols] = scaler.fit_transform(X_train[feature_cols])
    X_val[feature_cols]   = scaler.transform(X_val[feature_cols])
    X_test[feature_cols]  = scaler.transform(X_test[feature_cols])
    return X_train, X_val, X_test, scaler


def stage5_resample(
    X: pd.DataFrame,
    y: pd.Series
) -> tuple:
    """Undersample majority classes; SMOTE minority classes."""
    print("\n[Stage 5] Resampling ...")

    counts = y.value_counts()
    print(f"  Class distribution before resampling:\n{counts}")

    # Undersample majority
    under_strategy = {
        cls: min(count, UNDERSAMPLE_CEILING)
        for cls, count in counts.items()
        if count > UNDERSAMPLE_CEILING
    }
    if under_strategy:
        rus = RandomUnderSampler(
            sampling_strategy=under_strategy, random_state=42
        )
        X, y = rus.fit_resample(X, y)

    # SMOTE minority
    counts_after = pd.Series(y).value_counts()
    smote_strategy = {
        cls: SMOTE_TARGET
        for cls, count in counts_after.items()
        if count < SMOTE_THRESHOLD
    }
    if smote_strategy:
        sm = SMOTE(
            sampling_strategy=smote_strategy,
            k_neighbors=5,
            random_state=42
        )
        X, y = sm.fit_resample(X, y)

    counts_final = pd.Series(y).value_counts()
    print(f"  Class distribution after resampling:\n{counts_final}")
    return X, y


def encode_labels(df: pd.DataFrame, label_col: str) -> pd.Series:
    """Map string labels to integer class indices."""
    raw = df[label_col].str.strip()
    mapped = raw.map(LABEL_MAP)
    unmapped = mapped.isna().sum()
    if unmapped > 0:
        print(f"  Warning: {unmapped} rows with unknown labels — dropping")
        df = df[mapped.notna()]
        mapped = mapped.dropna()
    return mapped.astype(int)


def run_pipeline(input_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 55)
    print("  LeXNet — CIC-IDS2017 Preprocessing Pipeline")
    print("=" * 55)

    # Load
    df = load_raw_csvs(input_dir)

    # Detect label column
    label_col = ' Label' if ' Label' in df.columns else 'Label'

    # Stage 1
    df = stage1_artifact_removal(df)

    # Stage 2
    df = stage2_deduplication(df)

    # Encode labels early so we can use them in splits
    df['label'] = encode_labels(df, label_col)
    df = df.drop(columns=[label_col])
    label_col = 'label'

    # Stage 3
    df = stage3_feature_selection(df, label_col=label_col)

    # Split before normalization to prevent leakage
    feature_cols = [c for c in df.columns if c != label_col]
    X = df[feature_cols]
    y = df[label_col]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    # Stage 4: normalize
    X_train_df = pd.DataFrame(X_train, columns=feature_cols)
    X_val_df   = pd.DataFrame(X_val,   columns=feature_cols)
    X_test_df  = pd.DataFrame(X_test,  columns=feature_cols)

    X_train_df, X_val_df, X_test_df, scaler = stage4_normalize(
        X_train_df, X_val_df, X_test_df, feature_cols
    )

    # Stage 5: resample training only
    X_train_r, y_train_r = stage5_resample(
        X_train_df.values, y_train.values
    )

    # Save
    print("\n[Saving] Writing processed files ...")
    train_out = pd.DataFrame(X_train_r, columns=feature_cols)
    train_out['label'] = y_train_r

    val_out = X_val_df.copy()
    val_out['label'] = y_val.values

    test_out = X_test_df.copy()
    test_out['label'] = y_test.values

    train_out.to_csv(os.path.join(output_dir, 'train.csv'), index=False)
    val_out.to_csv(  os.path.join(output_dir, 'val.csv'),   index=False)
    test_out.to_csv( os.path.join(output_dir, 'test.csv'),  index=False)

    # Save feature list
    with open(os.path.join(output_dir, 'features.txt'), 'w') as f:
        f.write('\n'.join(feature_cols))

    print(f"\n  Train : {len(train_out):,} rows")
    print(f"  Val   : {len(val_out):,} rows")
    print(f"  Test  : {len(test_out):,} rows")
    print(f"\n  Saved to: {output_dir}")
    print("=" * 55)
    print("  Preprocessing complete.")
    print("=" * 55)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='CIC-IDS2017 Preprocessing Pipeline'
    )
    parser.add_argument(
        '--input_dir',  type=str, default='./data/raw',
        help='Directory containing raw CSV files'
    )
    parser.add_argument(
        '--output_dir', type=str, default='./data/processed',
        help='Directory to save processed CSV files'
    )
    args = parser.parse_args()
    run_pipeline(args.input_dir, args.output_dir)
