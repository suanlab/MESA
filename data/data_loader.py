"""
TEAP Data Loader

Unified data loading for 6 solar PV datasets:
1. Kernellog (private)
2. Kaggle Solar Power
3. PVDAQ NREL
4. OPSD Europe
5. PV-Fault Detection (6-class with real fault labels)
6. Solar TS Benchmark (binary, 20 panels)

Features:
- Future label generation for multiple horizons
- Temporal split strategies (purged walk-forward, blocked, expanding, sliding)
- Class-balanced sampling
- Auto seq_length adjustment for small datasets
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from collections import Counter
from dataclasses import dataclass
import logging

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default directories (can be overridden by environment variables)
WORK_DIR = Path(os.environ.get('MESA_WORK_DIR', str(Path(__file__).resolve().parent.parent)))
KERNELLOG_DATA_DIR = Path(os.environ.get('KERNELLOG_DATA_DIR', str(WORK_DIR.parent / 'data')))
SOLAR_DATA_DIR = Path(os.environ.get('SOLAR_DATA_DIR', str(WORK_DIR / 'solar_benchmark_data')))


@dataclass
class DataConfig:
    """Configuration for data loading."""
    seq_length: int = 24
    prediction_horizons: List[int] = None
    max_samples: int = 20000
    train_ratio: float = 0.8
    gap_ratio: float = 0.05
    n_splits: int = 5
    split_strategy: str = 'purged'  # purged, blocked, expanding, sliding
    scale_features: bool = False  # Default False: per-fold scaling recommended to avoid data leakage
    n_classes: int = 4  # Normal, Low, High Variability, Anomaly

    def __post_init__(self):
        if self.prediction_horizons is None:
            self.prediction_horizons = [1, 6, 12, 24]


class TemporalSplitter:
    """
    Temporal splitting strategies for time series cross-validation.

    Ensures train data is always BEFORE test data to prevent future leakage.
    """

    @staticmethod
    def purged_walk_forward(n_samples: int, n_splits: int = 5, gap_ratio: float = 0.1) -> List[Tuple]:
        """
        Purged Walk-Forward Validation.

        Adds embargo period between train and test to prevent information leakage.
        Reference: Advances in Financial Machine Learning (De Prado, 2018)
        """
        test_size = n_samples // (n_splits + 1)
        gap_size = int(n_samples * gap_ratio)

        splits = []
        for i in range(n_splits):
            test_start = (i + 1) * test_size + gap_size
            test_end = min(test_start + test_size, n_samples)
            train_end = test_start - gap_size

            if train_end > 0 and test_start < n_samples:
                train_idx = np.arange(0, train_end)
                test_idx = np.arange(test_start, test_end)
                splits.append((train_idx, test_idx))

        return splits

    @staticmethod
    def blocked_time_series_cv(n_samples: int, n_splits: int = 5, gap_ratio: float = 0.05) -> List[Tuple]:
        """
        Blocked Time Series Cross-Validation.

        Each fold uses earlier portion for training, later for testing with a gap.
        """
        gap_size = int(n_samples * gap_ratio)
        fold_size = n_samples // n_splits

        splits = []
        for i in range(n_splits - 1):
            train_end = (i + 1) * fold_size
            gap_end = train_end + gap_size
            test_end = min((i + 2) * fold_size, n_samples)

            if gap_end < test_end:
                train_idx = np.arange(0, train_end)
                test_idx = np.arange(gap_end, test_end)
                splits.append((train_idx, test_idx))

        return splits

    @staticmethod
    def expanding_window_cv(
        n_samples: int,
        n_splits: int = 5,
        gap_ratio: float = 0.05,
        min_train_ratio: float = 0.3
    ) -> List[Tuple]:
        """
        Expanding Window Cross-Validation.

        Training window grows over time; test window stays fixed size.
        """
        gap_size = int(n_samples * gap_ratio)
        test_size = n_samples // (n_splits + 2)
        min_train_size = int(n_samples * min_train_ratio)

        splits = []
        for i in range(n_splits):
            train_end = min_train_size + i * test_size
            gap_end = train_end + gap_size
            test_end = min(gap_end + test_size, n_samples)

            if gap_end < test_end and train_end < n_samples:
                train_idx = np.arange(0, train_end)
                test_idx = np.arange(gap_end, test_end)
                splits.append((train_idx, test_idx))

        return splits

    @staticmethod
    def sliding_window_cv(
        n_samples: int,
        n_splits: int = 5,
        train_ratio: float = 0.6,
        gap_ratio: float = 0.05
    ) -> List[Tuple]:
        """
        Sliding Window Cross-Validation.

        Fixed-size windows that slide through time with overlap.
        """
        total_window = n_samples // n_splits
        train_size = int(total_window * train_ratio)
        gap_size = int(total_window * gap_ratio)
        test_size = total_window - train_size - gap_size

        splits = []
        for i in range(n_splits):
            start = i * (total_window // 2)
            train_start = start
            train_end = train_start + train_size
            gap_end = train_end + gap_size
            test_end = min(gap_end + test_size, n_samples)

            if test_end <= n_samples and gap_end < test_end:
                train_idx = np.arange(train_start, train_end)
                test_idx = np.arange(gap_end, test_end)
                splits.append((train_idx, test_idx))

        return splits

    @classmethod
    def get_splits(
        cls,
        n_samples: int,
        strategy: str = 'purged',
        n_splits: int = 5,
        gap_ratio: float = 0.05
    ) -> List[Tuple]:
        """Get splits based on specified strategy."""
        if strategy == 'purged':
            return cls.purged_walk_forward(n_samples, n_splits, gap_ratio)
        elif strategy == 'blocked':
            return cls.blocked_time_series_cv(n_samples, n_splits, gap_ratio)
        elif strategy == 'expanding':
            return cls.expanding_window_cv(n_samples, n_splits, gap_ratio)
        elif strategy == 'sliding':
            return cls.sliding_window_cv(n_samples, n_splits, gap_ratio=gap_ratio)
        else:
            raise ValueError(f"Unknown split strategy: {strategy}")


def create_sequences(data: np.ndarray, seq_length: int) -> np.ndarray:
    """Create sequences preserving temporal order."""
    sequences = []
    for i in range(len(data) - seq_length + 1):
        sequences.append(data[i:i + seq_length])
    return np.array(sequences)


def generate_domain_labels(
    X: np.ndarray,
    global_stats: Optional[Dict] = None
) -> Tuple[np.ndarray, Dict]:
    """
    Generate domain-based labels using statistical thresholds.

    Design choice: Labels are computed from global statistics over the full dataset
    to provide consistent class definitions across all CV folds. This mirrors
    real-world deployment where domain experts define anomaly thresholds based on
    historical operational data. If per-fold labeling is needed, pass global_stats
    computed only from training data.

    Labels:
    0 - Normal: Within 1 std of mean
    1 - Low Generation: Below mean - 1.5 std
    2 - High Variability: Variance > 2x average variance
    3 - Power Anomaly: Extreme values or patterns
    """
    n_samples, seq_len, n_features = X.shape

    # Compute global statistics if not provided
    if global_stats is None:
        global_stats = {
            'mean': np.mean(X),
            'std': np.std(X),
            'var_mean': np.var(X.reshape(-1, seq_len * n_features), axis=1).mean(),
            'p10': np.percentile(X.mean(axis=(1, 2)), 10),
            'p90': np.percentile(X.mean(axis=(1, 2)), 90),
        }

    labels = np.zeros(n_samples, dtype=int)

    # Per-sequence statistics
    seq_means = X.mean(axis=(1, 2))
    seq_vars = X.var(axis=(1, 2))
    seq_maxs = X.max(axis=(1, 2))
    seq_mins = X.min(axis=(1, 2))

    # Class 1: Low Generation
    low_threshold = min(global_stats['p10'], global_stats['mean'] - 1.5 * global_stats['std'])
    labels[seq_means < low_threshold] = 1

    # Class 2: High Variability
    high_var_threshold = global_stats['var_mean'] * 2
    labels[(labels == 0) & (seq_vars > high_var_threshold)] = 2

    # Class 3: Power Anomaly
    range_threshold = global_stats['std'] * 4
    seq_ranges = seq_maxs - seq_mins
    labels[(labels == 0) & (seq_ranges > range_threshold)] = 3

    high_threshold = global_stats['mean'] + 2 * global_stats['std']
    labels[(labels == 0) & (seq_maxs > high_threshold)] = 3

    return labels, global_stats


def generate_future_labels(
    X: np.ndarray,
    horizons: List[int],
    change_threshold: float = 0.2
) -> Tuple[List[np.ndarray], int]:
    """
    Generate future change labels for multiple horizons.

    Labels:
    0 - Stable: Future similar to current
    1 - Decrease: Future significantly lower
    2 - Increase: Future significantly higher
    3 - Volatility Change: Future has different variability

    Returns:
        future_labels: List of label arrays for each horizon
        valid_length: Number of valid samples (after accounting for max horizon)
    """
    max_horizon = max(horizons)
    n_valid = len(X) - max_horizon

    if n_valid <= 0:
        return [], 0

    future_labels = []

    for horizon in horizons:
        labels = np.zeros(n_valid, dtype=int)

        for i in range(n_valid):
            current = X[i]
            future = X[i + horizon]

            current_mean = current.mean()
            future_mean = future.mean()
            current_var = current.var()
            future_var = future.var()

            # Relative change
            if current_mean != 0:
                mean_change = (future_mean - current_mean) / abs(current_mean)
            else:
                mean_change = 0 if future_mean == 0 else 1.0

            # Label based on change
            if mean_change < -change_threshold:
                labels[i] = 1  # Decrease
            elif mean_change > change_threshold:
                labels[i] = 2  # Increase
            elif current_var > 0 and abs(future_var - current_var) / current_var > change_threshold:
                labels[i] = 3  # Volatility change

        future_labels.append(labels)

    return future_labels, n_valid


class TEAPDataset(Dataset):
    """
    PyTorch Dataset for TEAP model.

    Handles:
    - Input sequences
    - Current timestep labels
    - Future prediction labels for multiple horizons
    """

    def __init__(
        self,
        X: np.ndarray,
        class_labels: np.ndarray,
        future_labels: List[np.ndarray],
        transform: Optional[callable] = None
    ):
        self.X = torch.FloatTensor(X)
        self.class_labels = torch.LongTensor(class_labels)
        self.future_labels = [torch.LongTensor(fl) for fl in future_labels]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = self.X[idx]
        if self.transform:
            x = self.transform(x)

        sample = {
            'x': x,
            'class_label': self.class_labels[idx],
            'future_labels': [fl[idx] for fl in self.future_labels]
        }
        return sample


class SolarDataLoader:
    """
    Unified data loader for all solar PV datasets.

    Supports:
    - kernellog, kaggle_solar, pvdaq_nrel, opsd_europe, pv_fault, solar_ts_benchmark
    """

    def __init__(self, config: DataConfig):
        self.config = config
        self.scaler = StandardScaler() if config.scale_features else None
        self.global_stats = None

    def load_dataset(self, dataset_name: str) -> Optional[Dict]:
        """Load a specific dataset."""
        loaders = {
            'kernellog': self._load_kernellog,
            'kaggle_solar': self._load_kaggle_solar,
            'pvdaq_nrel': self._load_pvdaq,
            'opsd_europe': self._load_opsd,
            'pv_fault': self._load_pv_fault,
            'solar_ts_benchmark': self._load_solar_ts_benchmark,
            'pvdaq_2107': self._load_pvdaq_2107,
            'gefcom2014': self._load_gefcom2014,
            'gpvs_faults': self._load_gpvs_faults,
            'nab': self._load_nab,
        }

        if dataset_name not in loaders:
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(loaders.keys())}")

        return loaders[dataset_name]()

    def _load_kernellog(self) -> Optional[Dict]:
        """Load Kernellog private data."""
        logger.info("Loading Kernellog data...")

        all_data = []
        date_range = pd.date_range(start='2025-01-01', end='2025-06-30', freq='D')

        for date in date_range:
            file_path = KERNELLOG_DATA_DIR / f"{date.strftime('%Y-%m-%d')}-커널로그1호-5m.csv"
            if file_path.exists():
                try:
                    df = pd.read_csv(file_path)
                    if 'date_time' in df.columns:
                        df['date_time'] = pd.to_datetime(df['date_time'])
                        all_data.append(df)
                except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
                    logger.warning(f"Failed to load {file_path}: {e}")
                    continue
                except Exception as e:
                    logger.warning(f"Unexpected error loading {file_path}: {e}")
                    continue

        if not all_data:
            logger.warning("No Kernellog data found")
            return None

        data = pd.concat(all_data, ignore_index=True)
        logger.info(f"Loaded {len(data)} records")

        features = ['i_out (A)', 'v_in (V)', 'v_out (V)', 'p (W)']

        # Use multiple panels for diversity
        panels = data['map_id'].unique()
        np.random.seed(42)
        selected_panels = np.random.choice(panels, min(30, len(panels)), replace=False)

        all_sequences = []
        for panel_id in selected_panels:
            panel_data = data[data['map_id'] == panel_id].copy()
            panel_data = panel_data.sort_values('date_time')
            panel_data = panel_data.set_index('date_time')
            hourly = panel_data[features].resample('1H').mean()
            hourly = hourly.ffill().bfill()

            if len(hourly) >= self.config.seq_length:
                seqs = create_sequences(hourly.values, self.config.seq_length)
                all_sequences.extend(seqs)

        if not all_sequences:
            return None

        X = np.array(all_sequences)
        logger.info(f"Created {len(X)} sequences from Kernellog")

        if len(X) > self.config.max_samples:
            X = X[-self.config.max_samples:]

        return {'X': X, 'n_features': 4, 'name': 'kernellog', 'feature_names': features}

    def _load_kaggle_solar(self) -> Optional[Dict]:
        """Load Kaggle Solar Power data."""
        logger.info("Loading Kaggle Solar data...")

        data_dir = SOLAR_DATA_DIR / 'kaggle_solar_power'
        gen_file = data_dir / 'Plant_1_Generation_Data.csv'

        if not gen_file.exists():
            logger.warning("Kaggle Solar data not found")
            return None

        gen = pd.read_csv(gen_file)
        gen['DATE_TIME'] = pd.to_datetime(gen['DATE_TIME'], format='%d-%m-%Y %H:%M')
        gen = gen.sort_values('DATE_TIME')

        all_sequences = []
        feature_names = ['DC_POWER', 'AC_POWER', 'DAILY_YIELD', 'efficiency']

        for inv_id in gen['SOURCE_KEY'].unique()[:5]:
            inv_data = gen[gen['SOURCE_KEY'] == inv_id].copy()
            inv_data['efficiency'] = np.where(
                inv_data['DC_POWER'] > 0,
                inv_data['AC_POWER'] / inv_data['DC_POWER'],
                0
            )

            X_flat = inv_data[feature_names].values
            X_flat = np.nan_to_num(X_flat, nan=0.0)

            if len(X_flat) >= self.config.seq_length:
                seqs = create_sequences(X_flat, self.config.seq_length)
                all_sequences.extend(seqs)

        if not all_sequences:
            return None

        X = np.array(all_sequences)
        logger.info(f"Created {len(X)} sequences from Kaggle Solar")

        if len(X) > self.config.max_samples:
            X = X[-self.config.max_samples:]

        return {'X': X, 'n_features': 4, 'name': 'kaggle_solar', 'feature_names': feature_names}

    def _load_pvdaq(self) -> Optional[Dict]:
        """Load PVDAQ NREL data.

        Loads all available inverter data files and creates sequences for
        time-series analysis. Uses all data from each inverter file.
        """
        logger.info("Loading PVDAQ data...")

        pvdaq_dir = SOLAR_DATA_DIR / 'pvdaq'
        all_sequences = []
        feature_names = None

        inv_files = ['2105_inv01_data.csv', '2105_inv02_data.csv', '2105_inv03_data.csv']
        for inv_file in inv_files:
            file_path = pvdaq_dir / inv_file
            if not file_path.exists():
                logger.debug(f"File not found: {file_path}")
                continue

            try:
                df = pd.read_csv(file_path, low_memory=False)
                df.columns = [c.lower() for c in df.columns]

                if 'measured_on' in df.columns:
                    df['measured_on'] = pd.to_datetime(df['measured_on'])
                    df = df.sort_values('measured_on')

                feature_cols = [c for c in df.columns
                              if c != 'measured_on' and df[c].dtype in [np.float64, np.int64]][:10]

                if feature_names is None:
                    feature_names = feature_cols

                X_flat = df[feature_cols].values.astype(float)
                X_flat = np.nan_to_num(X_flat, nan=0.0, posinf=0.0, neginf=0.0)
                X_flat = np.clip(X_flat, -1e6, 1e6)

                valid_mask = np.any(X_flat != 0, axis=1)
                X_flat = X_flat[valid_mask]

                if len(X_flat) >= self.config.seq_length:
                    seqs = create_sequences(X_flat, self.config.seq_length)
                    all_sequences.extend(seqs)  # Use all sequences, not just 1/3
                    logger.debug(f"Added {len(seqs)} sequences from {inv_file}")

            except Exception as e:
                logger.warning(f"Error loading {inv_file}: {e}")
                continue

        if not all_sequences:
            logger.warning("PVDAQ data not found")
            return None

        X = np.array(all_sequences)
        logger.info(f"Created {len(X)} sequences from PVDAQ data")

        if len(X) > self.config.max_samples:
            X = X[-self.config.max_samples:]

        return {'X': X, 'n_features': X.shape[2], 'name': 'pvdaq_nrel', 'feature_names': feature_names}

    def _load_opsd(self) -> Optional[Dict]:
        """Load OPSD Europe data."""
        logger.info("Loading OPSD Europe data...")

        data_file = SOLAR_DATA_DIR / 'opsd_solar' / 'opsd_solar.csv'
        if not data_file.exists():
            data_file = SOLAR_DATA_DIR / 'opsd_europe' / 'opsd.csv'

        if not data_file.exists():
            logger.warning("OPSD data not found")
            return None

        df = pd.read_csv(data_file, low_memory=False)
        logger.info(f"Loaded {len(df)} records")

        time_cols = [c for c in df.columns if 'time' in c.lower() or 'date' in c.lower()]
        if time_cols:
            df = df.sort_values(time_cols[0])

        numeric_cols = df.select_dtypes(include=[np.number]).columns[:10].tolist()
        X_flat = df[numeric_cols].values.astype(float)
        X_flat = np.nan_to_num(X_flat, nan=0.0)

        valid_mask = np.any(X_flat != 0, axis=1)
        X_flat = X_flat[valid_mask]

        X = create_sequences(X_flat, self.config.seq_length)
        logger.info(f"Created {len(X)} sequences from OPSD")

        if len(X) > self.config.max_samples:
            X = X[-self.config.max_samples:]

        return {'X': X, 'n_features': len(numeric_cols), 'name': 'opsd_europe', 'feature_names': numeric_cols}

    def _load_pv_fault(self) -> Optional[Dict]:
        """Load PV-Fault Detection data (has real labels).

        Prefers 6-class format (pv_fault_train.csv) with fault types:
        0=Normal, 1=Line-Line, 2=Ground, 3=Open-Circuit, 4=Partial-Shading, 5=Degradation
        Falls back to 4-class format (train data.csv, semicolon-separated).
        """
        logger.info("Loading PV-Fault data...")

        data_dir = SOLAR_DATA_DIR / 'pv_fault_detection'

        # Prefer 6-class format
        train_file_6class = data_dir / 'pv_fault_train.csv'
        test_file_6class = data_dir / 'pv_fault_test.csv'

        if train_file_6class.exists():
            logger.info("Using 6-class PV-Fault format (pv_fault_train.csv)")
            train_df = pd.read_csv(train_file_6class)
            test_df = pd.read_csv(test_file_6class)
            all_df = pd.concat([train_df, test_df], ignore_index=True)

            feature_cols = [c for c in all_df.columns if c not in ('label', 'fault_type')]
            X_flat = all_df[feature_cols].values.astype(float)
            y_flat = all_df['label'].values.astype(int)
            n_classes = 6
            fault_type_names = ['Normal', 'Line-Line', 'Ground', 'Open-Circuit',
                                'Partial-Shading', 'Degradation']
        else:
            # Fallback to 4-class
            train_file = data_dir / 'train data.csv'
            test_file = data_dir / 'test data.csv'
            if not train_file.exists():
                logger.warning("PV-Fault data not found")
                return None

            train_df = pd.read_csv(train_file, sep=';')
            test_df = pd.read_csv(test_file, sep=';')
            all_df = pd.concat([train_df, test_df], ignore_index=True)

            feature_cols = [c for c in all_df.columns if c != 'class']
            X_flat = all_df[feature_cols].values.astype(float)
            y_flat = all_df['class'].values.astype(int)
            n_classes = int(np.max(y_flat) + 1)
            fault_type_names = None

        X_flat = np.nan_to_num(X_flat, nan=0.0)

        # Auto-adjust seq_length for small datasets
        if len(X_flat) < 5000:
            seq_length = min(self.config.seq_length, 12)
        else:
            seq_length = self.config.seq_length
        seq_length = min(seq_length, len(X_flat) // 10)
        if seq_length < 4:
            seq_length = 4

        X = create_sequences(X_flat, seq_length)
        y_seq = y_flat[seq_length - 1:][:len(X)]

        logger.info(f"Created {len(X)} sequences (seq_len={seq_length}, {n_classes} classes) from PV-Fault")

        if len(X) > self.config.max_samples:
            indices = np.random.choice(len(X), self.config.max_samples, replace=False)
            indices = np.sort(indices)
            X = X[indices]
            y_seq = y_seq[indices]

        result = {
            'X': X,
            'y': y_seq,
            'n_features': len(feature_cols),
            'name': 'pv_fault',
            'feature_names': feature_cols,
            'has_labels': True,
            'n_classes': n_classes,
        }
        if fault_type_names:
            result['fault_type_names'] = fault_type_names
        return result

    def _load_solar_ts_benchmark(self) -> Optional[Dict]:
        """Load Solar TS Benchmark data (binary labels, 20 panels).

        86,400 samples, 9 columns (timestamp, panel_id, 6 features, label).
        Processes per-panel, concatenates, and limits to max_samples.
        """
        logger.info("Loading Solar TS Benchmark data...")

        data_file = SOLAR_DATA_DIR / 'solar_ts_benchmark' / 'solar_ts_benchmark.csv'
        if not data_file.exists():
            logger.warning("Solar TS Benchmark data not found")
            return None

        df = pd.read_csv(data_file)
        feature_cols = ['irradiance', 'ambient_temp', 'module_temp', 'current', 'voltage', 'power']

        all_sequences = []
        all_labels = []

        for panel_id in sorted(df['panel_id'].unique()):
            panel_data = df[df['panel_id'] == panel_id].copy()
            panel_data = panel_data.sort_values('timestamp')

            X_flat = panel_data[feature_cols].values.astype(float)
            y_flat = panel_data['label'].values.astype(int)
            X_flat = np.nan_to_num(X_flat, nan=0.0)

            if len(X_flat) >= self.config.seq_length:
                seqs = create_sequences(X_flat, self.config.seq_length)
                labels = y_flat[self.config.seq_length - 1:][:len(seqs)]
                all_sequences.extend(seqs)
                all_labels.extend(labels)

        if not all_sequences:
            return None

        X = np.array(all_sequences)
        y = np.array(all_labels)
        logger.info(f"Created {len(X)} sequences from Solar TS Benchmark (label dist: {dict(zip(*np.unique(y, return_counts=True)))})")

        if len(X) > self.config.max_samples:
            # Stratified sampling to preserve label distribution
            np.random.seed(42)
            indices = np.arange(len(X))
            selected = []
            for label_val in np.unique(y):
                label_idx = indices[y == label_val]
                n_select = int(self.config.max_samples * len(label_idx) / len(X))
                n_select = max(n_select, 1)
                chosen = np.random.choice(label_idx, min(n_select, len(label_idx)), replace=False)
                selected.extend(chosen)
            selected = np.sort(selected)[:self.config.max_samples]
            X = X[selected]
            y = y[selected]

        return {
            'X': X,
            'y': y,
            'n_features': len(feature_cols),
            'name': 'solar_ts_benchmark',
            'feature_names': feature_cols,
            'has_labels': True,
            'n_classes': 2,
        }

    def _load_pvdaq_2107(self) -> Optional[Dict]:
        """Load PVDAQ System 2107 data (24 inverters, system-level aggregation).

        File: solar_benchmark_data/pvdaq/2107_electrical_data_v1.csv
        632K rows, 120 columns (measured_on + 24 inverters × 5 measurements each).
        Creates system-level aggregate features and removes nighttime rows.
        """
        logger.info("Loading PVDAQ-2107 data...")

        data_file = SOLAR_DATA_DIR / 'pvdaq' / '2107_electrical_data_v1.csv'
        if not data_file.exists():
            logger.warning("PVDAQ-2107 data not found")
            return None

        # Only load ac_power columns + timestamp to save memory
        # Column pattern: inv_XX_ac_power_inv_XXXXXX
        import csv
        with open(data_file, 'r') as f:
            header = next(csv.reader(f))

        ac_power_cols = [c for c in header if 'ac_power' in c]
        dc_voltage_cols = [c for c in header if 'dc_voltage' in c]
        dc_current_cols = [c for c in header if 'dc_current' in c]
        usecols = ['measured_on'] + ac_power_cols + dc_voltage_cols + dc_current_cols

        df = pd.read_csv(data_file, usecols=usecols, low_memory=False)
        df['measured_on'] = pd.to_datetime(df['measured_on'])
        df = df.sort_values('measured_on')

        # Build system-level aggregate features
        ac_power_vals = df[ac_power_cols].values.astype(float)
        dc_voltage_vals = df[dc_voltage_cols].values.astype(float)
        dc_current_vals = df[dc_current_cols].values.astype(float)

        ac_power_vals = np.nan_to_num(ac_power_vals, nan=0.0)
        dc_voltage_vals = np.nan_to_num(dc_voltage_vals, nan=0.0)
        dc_current_vals = np.nan_to_num(dc_current_vals, nan=0.0)

        feature_names = [
            'total_ac_power', 'mean_ac_power', 'std_ac_power',
            'mean_dc_voltage', 'std_dc_voltage', 'active_inverters'
        ]

        total_ac_power = ac_power_vals.sum(axis=1)
        mean_ac_power = ac_power_vals.mean(axis=1)
        std_ac_power = ac_power_vals.std(axis=1)
        mean_dc_voltage = dc_voltage_vals.mean(axis=1)
        std_dc_voltage = dc_voltage_vals.std(axis=1)
        active_inverters = (ac_power_vals > 0).sum(axis=1).astype(float)

        X_flat = np.column_stack([
            total_ac_power, mean_ac_power, std_ac_power,
            mean_dc_voltage, std_dc_voltage, active_inverters
        ])

        # Remove nighttime rows (all features zero or near-zero)
        valid_mask = total_ac_power > 0.1
        X_flat = X_flat[valid_mask]
        X_flat = np.clip(X_flat, -1e6, 1e6)

        logger.info(f"PVDAQ-2107: {len(X_flat)} daytime rows from {len(df)} total")

        if len(X_flat) < self.config.seq_length:
            logger.warning("PVDAQ-2107: Not enough data after filtering")
            return None

        X = create_sequences(X_flat, self.config.seq_length)

        if len(X) > self.config.max_samples:
            X = X[-self.config.max_samples:]

        logger.info(f"Created {len(X)} sequences from PVDAQ-2107")

        return {
            'X': X,
            'n_features': 6,
            'name': 'pvdaq_2107',
            'feature_names': feature_names,
        }

    def _load_gefcom2014(self) -> Optional[Dict]:
        """Load GEFCom2014 Solar Power Forecasting data.

        File: solar_benchmark_data/gefcom2014/solar.csv
        3 solar zones, hourly data, ~17,520 rows.
        Creates 6 features from zone powers.
        """
        logger.info("Loading GEFCom2014 data...")

        data_file = SOLAR_DATA_DIR / 'gefcom2014' / 'solar.csv'
        if not data_file.exists():
            logger.warning("GEFCom2014 data not found")
            return None

        df = pd.read_csv(data_file, low_memory=False)
        logger.info(f"Loaded {len(df)} records from GEFCom2014")

        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp')

        # Build features from 3 zone powers
        power_cols = [c for c in df.columns if c.startswith('POWER')]
        if not power_cols:
            logger.warning("GEFCom2014: No POWER columns found")
            return None

        power_vals = df[power_cols].values.astype(float)
        power_vals = np.nan_to_num(power_vals, nan=0.0)

        feature_names = list(power_cols) + ['total_power', 'power_std', 'power_ratio']

        total_power = power_vals.sum(axis=1)
        power_std = power_vals.std(axis=1)
        # Ratio of max zone to total (diversity metric)
        with np.errstate(divide='ignore', invalid='ignore'):
            power_ratio = np.where(
                total_power > 0,
                power_vals.max(axis=1) / total_power,
                0.0
            )

        X_flat = np.column_stack([power_vals, total_power, power_std, power_ratio])

        # Remove nighttime rows
        valid_mask = total_power > 0.1
        X_flat = X_flat[valid_mask]

        logger.info(f"GEFCom2014: {len(X_flat)} daytime rows")

        if len(X_flat) < self.config.seq_length:
            logger.warning("GEFCom2014: Not enough data after filtering")
            return None

        X = create_sequences(X_flat, self.config.seq_length)

        if len(X) > self.config.max_samples:
            X = X[-self.config.max_samples:]

        logger.info(f"Created {len(X)} sequences from GEFCom2014")

        return {
            'X': X,
            'n_features': len(feature_names),
            'name': 'gefcom2014',
            'feature_names': feature_names,
        }

    def _load_gpvs_faults(self) -> Optional[Dict]:
        """Load GPVS-Faults (Grid-connected PV System Faults) dataset.

        Mendeley Data: 13 features, 8 fault scenarios (1 normal + 7 fault types).
        Uses downsampled version (~216K rows) for tractability.
        Real experimental fault labels (has_labels=True).
        """
        logger.info("Loading GPVS-Faults data...")

        data_dir = SOLAR_DATA_DIR / 'gpvs_faults'
        data_file = data_dir / 'gpvs_faults_downsampled.csv'
        if not data_file.exists():
            data_file = data_dir / 'gpvs_faults_combined.csv'
        if not data_file.exists():
            logger.warning("GPVS-Faults data not found")
            return None

        df = pd.read_csv(data_file)
        logger.info(f"Loaded {len(df)} records from GPVS-Faults")

        feature_cols = ['Ipv', 'Vpv', 'Vdc', 'ia', 'ib', 'ic', 'va', 'vb', 'vc',
                        'Iabc', 'If', 'Vabc', 'Vf']
        # Use only columns that exist
        feature_cols = [c for c in feature_cols if c in df.columns]

        if 'fault_type' not in df.columns:
            logger.warning("GPVS-Faults: No fault_type column")
            return None

        X_flat = df[feature_cols].values.astype(float)
        y_flat = df['fault_type'].values.astype(int)
        X_flat = np.nan_to_num(X_flat, nan=0.0, posinf=0.0, neginf=0.0)

        n_classes = int(np.max(y_flat) + 1)

        # Auto-adjust seq_length for large datasets
        seq_length = self.config.seq_length

        X = create_sequences(X_flat, seq_length)
        y_seq = y_flat[seq_length - 1:][:len(X)]

        logger.info(f"Created {len(X)} sequences (seq_len={seq_length}, {n_classes} classes) from GPVS-Faults")

        if len(X) > self.config.max_samples:
            # Stratified sampling
            np.random.seed(42)
            indices = np.arange(len(X))
            selected = []
            for label_val in np.unique(y_seq):
                label_idx = indices[y_seq == label_val]
                n_select = int(self.config.max_samples * len(label_idx) / len(X))
                n_select = max(n_select, 1)
                chosen = np.random.choice(label_idx, min(n_select, len(label_idx)), replace=False)
                selected.extend(chosen)
            selected = np.sort(selected)[:self.config.max_samples]
            X = X[selected]
            y_seq = y_seq[selected]

        fault_type_names = ['Normal', 'Line-Line PV', 'Ground PV', 'Partial Shading',
                            'Degradation', 'Open-Circuit Inv', 'Short-Circuit L-G', 'Short-Circuit L-L']

        return {
            'X': X,
            'y': y_seq,
            'n_features': len(feature_cols),
            'name': 'gpvs_faults',
            'feature_names': feature_cols,
            'has_labels': True,
            'n_classes': n_classes,
            'fault_type_names': fault_type_names[:n_classes],
        }

    def _load_nab(self) -> Optional[Dict]:
        """Load NAB (Numenta Anomaly Benchmark) realKnownCause subset.

        Multiple univariate time series with known anomaly timestamps.
        We create multivariate features from rolling statistics and combine files.
        Binary labels (normal/anomaly with window around anomaly points).
        """
        logger.info("Loading NAB realKnownCause data...")

        data_dir = SOLAR_DATA_DIR / 'nab'
        labels_file = data_dir / 'combined_labels.json'

        if not data_dir.exists():
            logger.warning("NAB data not found")
            return None

        # Load labels
        anomaly_timestamps = {}
        if labels_file.exists():
            import json
            with open(labels_file) as f:
                all_labels = json.load(f)
            # Filter to realKnownCause entries
            for key, timestamps in all_labels.items():
                if 'realKnownCause' in key:
                    fname = key.split('/')[-1]
                    anomaly_timestamps[fname] = [pd.Timestamp(t) for t in timestamps]

        csv_files = sorted(data_dir.glob('*.csv'))
        if not csv_files:
            logger.warning("NAB: No CSV files found")
            return None

        all_sequences = []
        all_labels_list = []

        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                if 'timestamp' not in df.columns or 'value' not in df.columns:
                    continue

                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df = df.sort_values('timestamp')

                # Create multivariate features from rolling statistics
                values = df['value'].values.astype(float)
                values = np.nan_to_num(values, nan=0.0)

                # 6 features: value, rolling_mean_12, rolling_std_12, rolling_mean_48, diff, diff2
                s = pd.Series(values)
                feat_matrix = np.column_stack([
                    values,
                    s.rolling(12, min_periods=1).mean().values,
                    s.rolling(12, min_periods=1).std().fillna(0).values,
                    s.rolling(48, min_periods=1).mean().values,
                    s.diff().fillna(0).values,
                    s.diff().diff().fillna(0).values,
                ])

                # Generate binary labels (1 = anomaly window)
                # Use 1% of file length as window radius (NAB standard scoring uses windows)
                window_radius = max(10, len(df) // 100)
                labels = np.zeros(len(df), dtype=int)
                fname = csv_file.name
                if fname in anomaly_timestamps:
                    for anom_ts in anomaly_timestamps[fname]:
                        # Find closest index
                        time_diff = np.abs((df['timestamp'] - anom_ts).dt.total_seconds())
                        closest_idx = time_diff.argmin()
                        # Mark window around anomaly
                        start = max(0, closest_idx - window_radius)
                        end = min(len(df), closest_idx + window_radius + 1)
                        labels[start:end] = 1

                if len(feat_matrix) >= self.config.seq_length:
                    seqs = create_sequences(feat_matrix, self.config.seq_length)
                    seq_labels = labels[self.config.seq_length - 1:][:len(seqs)]
                    all_sequences.extend(seqs)
                    all_labels_list.extend(seq_labels)

            except Exception as e:
                logger.warning(f"Error loading NAB file {csv_file.name}: {e}")
                continue

        if not all_sequences:
            logger.warning("NAB: No sequences created")
            return None

        X = np.array(all_sequences)
        y = np.array(all_labels_list)
        logger.info(f"Created {len(X)} sequences from NAB (label dist: {dict(zip(*np.unique(y, return_counts=True)))})")

        if len(X) > self.config.max_samples:
            # Stratified sampling
            np.random.seed(42)
            indices = np.arange(len(X))
            selected = []
            for label_val in np.unique(y):
                label_idx = indices[y == label_val]
                n_select = int(self.config.max_samples * len(label_idx) / len(X))
                n_select = max(n_select, 1)
                chosen = np.random.choice(label_idx, min(n_select, len(label_idx)), replace=False)
                selected.extend(chosen)
            selected = np.sort(selected)[:self.config.max_samples]
            X = X[selected]
            y = y[selected]

        feature_names = ['value', 'rolling_mean_12', 'rolling_std_12', 'rolling_mean_48', 'diff', 'diff2']

        return {
            'X': X,
            'y': y,
            'n_features': len(feature_names),
            'name': 'nab',
            'feature_names': feature_names,
            'has_labels': True,
            'n_classes': 2,
        }

    def prepare_data(
        self,
        dataset_name: str,
        return_loader: bool = True
    ) -> Tuple[Dict, Optional[DataLoader], Optional[DataLoader]]:
        """
        Load and prepare data for training.

        Returns:
            data_info: Dictionary with dataset information
            train_loader: DataLoader for training (if return_loader=True)
            val_loader: DataLoader for validation (if return_loader=True)
        """
        # Load raw data
        data = self.load_dataset(dataset_name)
        if data is None:
            raise ValueError(f"Failed to load dataset: {dataset_name}")

        X = data['X']
        n_samples, seq_len, n_features = X.shape

        # Scale features (WARNING: fitting scaler on full data before CV split
        # causes data leakage. For proper evaluation, set scale_features=False
        # and apply per-fold scaling in the experiment code.)
        if self.scaler is not None:
            logger.warning("Scaling full dataset in loader. For proper CV, use scale_features=False and per-fold scaling.")
            X_flat = X.reshape(-1, n_features)
            X_scaled = self.scaler.fit_transform(X_flat)
            X = X_scaled.reshape(n_samples, seq_len, n_features)

        # Generate current timestep labels
        if 'y' in data and data.get('has_labels', False):
            class_labels = data['y']
        else:
            class_labels, self.global_stats = generate_domain_labels(X, self.global_stats)

        # Generate future labels
        future_labels, valid_length = generate_future_labels(
            X, self.config.prediction_horizons
        )

        # Trim data to valid length
        if valid_length > 0:
            X = X[:valid_length]
            class_labels = class_labels[:valid_length]
        else:
            # If no future labels, use empty lists
            future_labels = [np.zeros(len(X), dtype=int) for _ in self.config.prediction_horizons]

        # Use n_classes from data dict if provided, else infer from labels
        n_classes = data.get('n_classes', int(np.max(class_labels) + 1))
        n_classes = max(n_classes, int(np.max(class_labels) + 1))

        data_info = {
            'name': data['name'],
            'n_samples': len(X),
            'n_features': n_features,
            'seq_length': seq_len,
            'n_classes': n_classes,
            'class_distribution': Counter(class_labels.tolist()),
            'feature_names': data.get('feature_names', None),
            'fault_type_names': data.get('fault_type_names', None),
        }

        if not return_loader:
            return data_info, X, class_labels, future_labels

        # Create train/val split
        n_train = int(len(X) * self.config.train_ratio)
        X_train, X_val = X[:n_train], X[n_train:]
        y_train, y_val = class_labels[:n_train], class_labels[n_train:]
        future_train = [fl[:n_train] for fl in future_labels]
        future_val = [fl[n_train:] for fl in future_labels]

        # Create datasets
        train_dataset = TEAPDataset(X_train, y_train, future_train)
        val_dataset = TEAPDataset(X_val, y_val, future_val)

        # Create class-balanced sampler for training
        class_counts = Counter(y_train.tolist())
        weights = [1.0 / class_counts[int(y)] for y in y_train]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=256,
            sampler=sampler,
            num_workers=4,
            pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=256,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        return data_info, train_loader, val_loader

    def get_cv_splits(
        self,
        dataset_name: str
    ) -> List[Tuple[TEAPDataset, TEAPDataset, Dict]]:
        """
        Get cross-validation splits for a dataset.

        Returns list of (train_dataset, test_dataset, fold_info) tuples.
        """
        # Load and prepare data
        data_info, X, class_labels, future_labels = self.prepare_data(
            dataset_name, return_loader=False
        )

        # Get temporal splits
        splits = TemporalSplitter.get_splits(
            len(X),
            strategy=self.config.split_strategy,
            n_splits=self.config.n_splits,
            gap_ratio=self.config.gap_ratio
        )

        cv_data = []
        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            # Split data
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = class_labels[train_idx], class_labels[test_idx]
            future_train = [fl[train_idx] for fl in future_labels]
            future_test = [fl[test_idx] for fl in future_labels]

            # Create datasets
            train_dataset = TEAPDataset(X_train, y_train, future_train)
            test_dataset = TEAPDataset(X_test, y_test, future_test)

            fold_info = {
                'fold': fold_idx + 1,
                'n_train': len(train_idx),
                'n_test': len(test_idx),
                'train_class_dist': Counter(y_train.tolist()),
                'test_class_dist': Counter(y_test.tolist())
            }

            cv_data.append((train_dataset, test_dataset, fold_info))

        return cv_data


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate function for TEAP dataset."""
    x = torch.stack([b['x'] for b in batch])
    class_labels = torch.stack([b['class_label'] for b in batch])

    n_horizons = len(batch[0]['future_labels'])
    future_labels = [
        torch.stack([b['future_labels'][h] for b in batch])
        for h in range(n_horizons)
    ]

    return {
        'x': x,
        'class_labels': class_labels,
        'future_labels': future_labels
    }


def get_class_weights(labels: np.ndarray) -> torch.Tensor:
    """Compute class weights for imbalanced classification."""
    class_counts = Counter(labels.tolist())
    n_samples = len(labels)
    n_classes = len(class_counts)

    weights = torch.zeros(n_classes)
    for cls, count in class_counts.items():
        weights[cls] = n_samples / (n_classes * count)

    return weights
