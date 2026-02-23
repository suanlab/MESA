#!/usr/bin/env python3
"""
Bootstrap 95% CI analysis for MESA ablation studies.

For each ablation table (meta-features, base models, meta-learners),
computes bootstrap CIs for mean F1 and delta vs reference variant.

Reference variants:
  - Meta-features: MESA-full
  - Base models: 10TEAP+5SOTA
  - Meta-learners: All-13
"""

import numpy as np
import pandas as pd
import os
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────
WORK_DIR = Path(os.environ.get('MESA_WORK_DIR', str(Path(__file__).resolve().parent)))
ABLATION_DIR = str(WORK_DIR / 'experiment_results_mesa_hybrid_v5' / 'ablation')
B = 10_000  # bootstrap resamples
SEED = 42
ALPHA = 0.05  # 95% CI → 2.5th and 97.5th percentiles

DATASETS = [
    "kernellog", "kaggle_solar", "pvdaq_nrel", "opsd_europe",
    "pv_fault", "solar_ts_benchmark", "pvdaq_2107", "gefcom2014"
]

ABLATION_CONFIGS = {
    "Meta-Features Ablation": {
        "file": "ablation_meta_features.csv",
        "reference": "MESA-full",
    },
    "Base Models Ablation": {
        "file": "ablation_base_models.csv",
        "reference": "10TEAP+5SOTA",
    },
    "Meta-Learners Ablation": {
        "file": "ablation_meta_learners.csv",
        "reference": "All-13",
    },
}


def bootstrap_mean_ci(values, B=10000, seed=42, alpha=0.05):
    """Bootstrap CI for the mean of `values`."""
    rng = np.random.RandomState(seed)
    n = len(values)
    boot_means = np.empty(B)
    for i in range(B):
        idx = rng.randint(0, n, size=n)
        boot_means[i] = values[idx].mean()
    lo = np.percentile(boot_means, 100 * alpha / 2)
    hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return boot_means, lo, hi


def bootstrap_delta_ci(values_variant, values_ref, B=10000, seed=42, alpha=0.05):
    """Bootstrap CI for the mean delta (variant - reference), paired by dataset."""
    rng = np.random.RandomState(seed)
    deltas = values_variant - values_ref
    n = len(deltas)
    boot_deltas = np.empty(B)
    for i in range(B):
        idx = rng.randint(0, n, size=n)
        boot_deltas[i] = deltas[idx].mean()
    lo = np.percentile(boot_deltas, 100 * alpha / 2)
    hi = np.percentile(boot_deltas, 100 * (1 - alpha / 2))
    return boot_deltas, lo, hi


def load_ablation(filepath):
    """Load ablation CSV and pivot to variant x dataset matrix."""
    df = pd.read_csv(filepath)
    # Filter to known datasets only
    df = df[df["dataset"].isin(DATASETS)]
    pivot = df.pivot(index="variant", columns="dataset", values="f1_mean")
    # Reorder columns to match DATASETS order
    pivot = pivot[DATASETS]
    return pivot


def analyze_ablation(name, config):
    """Run bootstrap analysis for one ablation table."""
    filepath = os.path.join(ABLATION_DIR, config["file"])
    ref_name = config["reference"]

    pivot = load_ablation(filepath)
    variants = list(pivot.index)

    # Ensure reference is first
    if ref_name in variants:
        variants.remove(ref_name)
        variants.insert(0, ref_name)

    ref_values = pivot.loc[ref_name].values.astype(float)  # shape (8,)

    print(f"\n{'='*90}")
    print(f"  {name}  (reference: {ref_name})")
    print(f"{'='*90}")
    print(f"{'Variant':<22s} {'Mean F1':>8s}  {'95% CI':>19s}  {'Delta':>8s}  {'Delta 95% CI':>19s}  {'Sig?':>5s}")
    print(f"{'-'*22} {'-'*8}  {'-'*19}  {'-'*8}  {'-'*19}  {'-'*5}")

    latex_rows = []

    for variant in variants:
        values = pivot.loc[variant].values.astype(float)
        mean_f1 = values.mean()

        # Bootstrap CI for mean F1
        _, f1_lo, f1_hi = bootstrap_mean_ci(values, B=B, seed=SEED, alpha=ALPHA)

        # Delta vs reference
        delta = mean_f1 - ref_values.mean()

        if variant == ref_name:
            # No delta for reference itself
            sig = ""
            delta_str = "---"
            delta_ci_str = "---"
            latex_row = (
                f"  {variant:<20s} & {mean_f1:.4f} & [{f1_lo:.4f}, {f1_hi:.4f}] "
                f"& --- & --- \\\\"
            )
        else:
            # Bootstrap CI for delta
            _, d_lo, d_hi = bootstrap_delta_ci(values, ref_values, B=B, seed=SEED, alpha=ALPHA)

            # Significant if CI does not contain 0
            if d_lo > 0 or d_hi < 0:
                sig = "*"
            else:
                sig = ""

            delta_str = f"{delta:+.4f}"
            delta_ci_str = f"[{d_lo:+.4f}, {d_hi:+.4f}]"
            latex_row = (
                f"  {variant:<20s} & {mean_f1:.4f} & [{f1_lo:.4f}, {f1_hi:.4f}] "
                f"& {delta:+.4f} & [{d_lo:+.4f}, {d_hi:+.4f}]{' $^*$' if sig else ''} \\\\"
            )

        print(f"{variant:<22s} {mean_f1:>8.4f}  [{f1_lo:.4f}, {f1_hi:.4f}]  {delta_str:>8s}  {delta_ci_str:>19s}  {sig:>5s}")
        latex_rows.append(latex_row)

    # Print LaTeX-ready version
    print(f"\n--- LaTeX table rows for: {name} ---")
    print("% Variant & Mean F1 & 95\\% CI & $\\Delta$ & $\\Delta$ 95\\% CI \\\\")
    for row in latex_rows:
        print(row)

    return variants


def main():
    np.random.seed(SEED)

    print("Bootstrap 95% CI Analysis for MESA Ablation Studies")
    print(f"B = {B:,} resamples, datasets = {len(DATASETS)}")
    print(f"Datasets: {', '.join(DATASETS)}")

    for name, config in ABLATION_CONFIGS.items():
        analyze_ablation(name, config)

    print(f"\n{'='*90}")
    print("Note: * indicates the delta CI excludes zero (statistically significant at 95% level).")
    print(f"{'='*90}")


if __name__ == "__main__":
    main()
