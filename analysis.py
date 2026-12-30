"""Data cleaning, scaling, and PCA on seven survey measures."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

FEATURES = ["PERMA", "DSES", "SME_affective", "SME_behavioral", "SME_cognitive",
            "Motivation_intrinsic", "Motivation_extrinsic"]

def preprocess(raw):
    missing_columns = sorted(set(FEATURES) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")
    x = raw[FEATURES].apply(pd.to_numeric, errors="coerce")
    missing = x.isna().sum()
    if x.isna().all().any():
        raise ValueError("At least one selected feature contains no numeric values.")
    x = x.fillna(x.median())
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Selected features must be finite after imputation.")
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    outliers = ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()
    return x, missing, outliers

def reduce_dimensions(x):
    # Min-Max normalization is a separate preprocessing demonstration.
    normalized = pd.DataFrame(MinMaxScaler().fit_transform(x), columns=FEATURES)
    # The recorded variance ratios reproduce with median imputation + standardization.
    standardized = StandardScaler().fit_transform(x)
    pca = PCA(n_components=5, svd_solver="full")
    scores = pca.fit_transform(standardized)
    variance = pd.DataFrame({
        "component": [f"PC{i}" for i in range(1, 6)],
        "explained_variance_pct": pca.explained_variance_ratio_ * 100,
        "cumulative_variance_pct": np.cumsum(pca.explained_variance_ratio_) * 100,
    })
    return normalized, scores, variance

def run(data_path, output_dir, assets_dir=None):
    raw = pd.read_csv(data_path)
    x, missing, outliers = preprocess(raw)
    normalized, scores, variance = reduce_dimensions(x)
    report = pd.DataFrame({"missing_before_imputation": missing,
                           "outlier_count_iqr": outliers,
                           "normalized_min": normalized.min(),
                           "normalized_max": normalized.max()})
    summary = {
        "input_rows": int(raw.shape[0]), "input_columns": int(raw.shape[1]),
        "selected_features": len(FEATURES),
        "missing_before_imputation": int(missing.sum()),
        "missing_after_imputation": int(x.isna().sum().sum()),
        "pca_output_shape": list(scores.shape),
        "retained_variance_pct": round(float(variance.cumulative_variance_pct.iloc[-1]), 4),
        "feature_reduction_pct": round((1 - scores.shape[1] / len(FEATURES)) * 100, 4),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    variance.to_csv(output_dir / "explained_variance.csv", index=False)
    report.to_csv(output_dir / "preprocessing_summary.csv", index_label="feature")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    asset_dir = Path(assets_dir) if assets_dir else output_dir
    asset_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    bars = ax.bar(variance.component, variance.explained_variance_pct,
                  color=["#1d6777", "#287d8b", "#4295a1", "#67aeb6", "#91c6c8"])
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set(title="Explained variance by principal component",
           ylabel="Explained variance (%)", xlabel="Principal component", ylim=(0, 37))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(asset_dir / "explained_variance.png", dpi=170)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/survey.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    args = parser.parse_args()
    run(args.data, args.output, args.assets)
