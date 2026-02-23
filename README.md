# MESA: Meta-Ensemble Stacking Architecture for PV Anomaly Detection

A three-layer meta-ensemble framework combining 10 TEAP temporal models, 5 SOTA anomaly detectors, and a meta-stacking layer for robust photovoltaic fault detection.

## Key Results

- **Mean Rank 3.00** across 8 diverse PV datasets (best among 17 methods)
- **Lowest cross-dataset variance** (Std = 0.081)
- **+15.2% F1 improvement** on real fault labels (PV-Fault) vs. next-best ensemble
- Significantly outperforms 11/16 baselines at p < 0.05 (Friedman test: chi2 = 88.10, p < 1e-11)

## Architecture

```
Layer 1: TEAP Ensemble (10 Conformer-VAE models with diverse configs)
Layer 2: SOTA Integration (AT, TranAD, DCdetector, OmniAnomaly, USAD)
Layer 3: Meta-Stacking (~557 meta-features -> HGB/RF meta-learner)
```

Novel meta-features:
- **Temporal Prediction Stability (TPS)**: Future prediction consistency across horizons
- **Cross-Layer Agreement (CLA)**: Inter-paradigm consensus between TEAP and SOTA models

## Installation

```bash
pip install -r requirements.txt
```

Requirements: Python >= 3.10, PyTorch >= 2.0, scikit-learn >= 1.3

## Quick Start

### Reproduce Main Results (Table 4)

```bash
python compare_mesa_hybrid_v5.py
```

This runs 5-fold purged walk-forward CV on 8 datasets with all baselines.
Results are saved to `experiment_results_mesa_hybrid_v5/`.

### Reproduce PyOD Baselines (LSCP, Feature Bagging, SUOD)

```bash
python compare_mesa_hybrid_v5b.py
```

### Reproduce Ablation Studies (Tables 5-7)

```bash
python mesa_v5_ablation.py
```

### Statistical Analysis (Table 8)

```bash
python analysis_per_fold_stats.py
```

### Classical ML Comparison (Table 11)

```bash
python experiment_classical_ml_baseline.py
```

### Window Length Ablation (Table B.14)

```bash
python experiment_window_ablation.py
```

## Project Structure

```
MESA/
├── models/
│   ├── teap_v3.py          # TEAP model (Conformer + VAE)
│   ├── components.py       # Building blocks (SE, Transformer, etc.)
│   ├── losses.py           # Loss functions (Focal, Contrastive, etc.)
│   └── __init__.py
├── data/
│   ├── data_loader.py      # Dataset loaders for all 8 datasets
│   └── __init__.py
├── configs/
│   └── teap_config.yaml    # Default hyperparameters
├── compare_mesa_hybrid_v5.py       # Main experiment script
├── compare_mesa_hybrid_v5b.py      # PyOD ensemble baselines
├── mesa_v5_ablation.py             # Ablation studies
├── analysis_per_fold_stats.py      # Statistical significance tests
├── analysis_ablation_ci.py         # Bootstrap CIs for ablation
├── analysis_tps_cla_fast.py        # TPS/CLA empirical validation
├── experiment_classical_ml_baseline.py  # Classical ML comparison
├── experiment_window_ablation.py   # Window length sensitivity
├── results/                        # Pre-computed experiment results
│   ├── mesa_v5_per_dataset.csv
│   ├── mesa_v5_per_fold.csv
│   ├── mesa_v5b_per_dataset.csv
│   └── ablation/
├── requirements.txt
└── README.md
```

## Datasets

| Dataset | Samples | Features | Classes | Labels | Source |
|---------|---------|----------|---------|--------|--------|
| Kernellog | 19,976 | 4 | 4 | Confirmed | Industrial PV |
| Kaggle-Solar | 15,510 | 4 | 4 | Pseudo | [Kaggle](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data) |
| PVDAQ-NREL | 19,976 | 5 | 4 | Pseudo | [NREL](https://pvdaq.nrel.gov/) |
| OPSD-Europe | 19,976 | 10 | 4 | Pseudo | [OPSD](https://open-power-system-data.org/) |
| PV-Fault | 665 | 40 | 6 | **Real** | [IEEE Access](https://doi.org/10.1109/ACCESS.2019.2902949) |
| Solar-TS | 19,975 | 6 | 2 | Synthetic | [GitHub](https://github.com/solar-ts-benchmark) |
| PVDAQ-2107 | 20,000 | 6 | 4 | Pseudo | [NREL](https://pvdaq.nrel.gov/) |
| GEFCom2014 | 7,874 | 6 | 4 | Pseudo | [IJF](https://doi.org/10.1016/j.ijforecast.2016.02.001) |

Public datasets are automatically downloaded on first run. The Kernellog dataset is proprietary and cannot be shared due to confidentiality agreements.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MESA_WORK_DIR` | Script directory | Working directory |
| `KERNELLOG_DATA_DIR` | `../data` | Kernellog data path |
| `SOLAR_DATA_DIR` | `./solar_benchmark_data` | Public datasets path |

## Citation

If you use this code, please cite:

```bibtex
@article{lee2026mesa,
  title={Robust Anomaly Detection in Photovoltaic Systems via Meta-Ensemble Stacking Architecture},
  author={Lee, Suan and Loh, Woong-Kee and Chung, Myoungsug},
  journal={Energy and AI},
  year={2026}
}
```

## License

This project is released under the MIT License.
