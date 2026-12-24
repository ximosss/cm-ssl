"""Standardized physiological signal preprocessing utilities for CM-SSL.

Fixes and best practices enforced across all datasets:
  1. Anti-aliased polyphase resampling (``scipy.signal.resample_poly``) to 125 Hz
     instead of naive linear interpolation or 61s zero-padding downsampling.
  2. Strict subject-level / recording-level train-val-test splits (and 5-fold CV
     for small-cohort datasets like PPG-DaLiA).
  3. Consistent units across tasks (e.g., respiratory rate in breaths/min).
  4. Real UCI Cuff-Less BP preprocessing with recording-level splits and explicit
     cross-dataset MIMIC-II / MIMIC-III overlap filtering utilities.
"""

from fractions import Fraction
from math import gcd
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly, welch


def resample_signal(signal: np.ndarray, fs_orig: float, fs_target: float = 125.0, axis: int = -1) -> np.ndarray:
    """Anti-aliased rational polyphase resampling along ``axis``."""
    if np.isclose(fs_orig, fs_target):
        return np.asarray(signal, dtype=np.float32)

    orig_frac = Fraction(fs_orig).limit_denominator(1000)
    target_frac = Fraction(fs_target).limit_denominator(1000)
    lcm_den = np.lcm(orig_frac.denominator, target_frac.denominator)

    orig_scaled = int(orig_frac * lcm_den)
    target_scaled = int(target_frac * lcm_den)
    common = gcd(orig_scaled, target_scaled)

    up = target_scaled // common
    down = orig_scaled // common

    resampled = resample_poly(np.asarray(signal, dtype=np.float64), up, down, axis=axis)
    return resampled.astype(np.float32)


def slice_fixed_windows(
    signal: np.ndarray,
    window_len: int = 1250,
    stride: int = 625,
    pad_short: bool = True,
) -> np.ndarray:
    """Segment a 1D (L,) or 2D (C, L) signal into fixed-length windows without distorting fs.

    If a recording is shorter than ``window_len`` and ``pad_short=True``, it is
    right-padded with zeros to ``window_len`` (preserving its true sampling rate).
    """
    arr = np.asarray(signal, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]

    c, length = arr.shape
    windows = []
    if length < window_len:
        if pad_short:
            padded = np.zeros((c, window_len), dtype=np.float32)
            padded[:, :length] = arr
            windows.append(padded)
    else:
        for start in range(0, length - window_len + 1, stride):
            windows.append(arr[:, start : start + window_len])
        # Capture tail segment if trailing portion is non-trivial
        if (length - window_len) % stride != 0:
            windows.append(arr[:, length - window_len : length])

    if not windows:
        return np.empty((0, window_len) if is_1d else (0, c, window_len), dtype=np.float32)

    stacked = np.stack(windows, axis=0)
    return stacked[:, 0, :] if is_1d else stacked


def subject_level_split(
    data_by_subject: Dict[str, Dict[str, np.ndarray]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    """Split subject-grouped data into disjoint train/val/test sets."""
    subject_ids = sorted(data_by_subject.keys())
    if len(subject_ids) < 3:
        raise ValueError(f"Need at least 3 subjects to split, got {len(subject_ids)}.")

    rng = np.random.default_rng(seed)
    rng.shuffle(subject_ids)

    n = len(subject_ids)
    train_end = max(1, int(round(n * train_ratio)))
    val_end = max(train_end + 1, train_end + max(1, int(round(n * val_ratio))))
    if val_end >= n:
        val_end = n - 1
        train_end = min(train_end, val_end - 1)

    train_ids = subject_ids[:train_end]
    val_ids = subject_ids[train_end:val_end]
    test_ids = subject_ids[val_end:]

    def _merge(ids):
        feats = np.concatenate([data_by_subject[sid]['features'] for sid in ids], axis=0)
        labs = np.concatenate([data_by_subject[sid]['labels'] for sid in ids], axis=0)
        return feats, labs

    return {
        'train': _merge(train_ids),
        'val': _merge(val_ids),
        'test': _merge(test_ids),
        'split_ids': {'train': train_ids, 'val': val_ids, 'test': test_ids},
    }


def subject_level_kfold(
    data_by_subject: Dict[str, Dict[str, np.ndarray]],
    n_folds: int = 5,
    seed: int = 42,
) -> List[dict]:
    """Generate ``n_folds`` disjoint subject-level train/val/test folds (recommended for PPG-DaLiA)."""
    subject_ids = sorted(data_by_subject.keys())
    if len(subject_ids) < n_folds or n_folds < 3:
        raise ValueError(f"Need n_folds >= 3 and len(subjects) >= n_folds; got {len(subject_ids)}, {n_folds}.")

    rng = np.random.default_rng(seed)
    rng.shuffle(subject_ids)
    fold_bins = [list(arr) for arr in np.array_split(subject_ids, n_folds)]

    def _merge(ids):
        feats = np.concatenate([data_by_subject[sid]['features'] for sid in ids], axis=0)
        labs = np.concatenate([data_by_subject[sid]['labels'] for sid in ids], axis=0)
        return feats, labs

    folds = []
    for f_idx in range(n_folds):
        test_ids = fold_bins[f_idx]
        val_ids = fold_bins[(f_idx + 1) % n_folds]
        train_ids = [sid for j in range(n_folds) if j not in (f_idx, (f_idx + 1) % n_folds) for sid in fold_bins[j]]
        folds.append({
            'fold': f_idx,
            'train': _merge(train_ids),
            'val': _merge(val_ids),
            'test': _merge(test_ids),
            'split_ids': {'train': train_ids, 'val': val_ids, 'test': test_ids},
        })
    return folds


def estimate_respiration_rate_bpm(
    resp_segment: np.ndarray,
    fs: float,
    min_hz: float = 0.1,
    max_hz: float = 0.5,
) -> float:
    """Estimate respiration rate in breaths per minute (bpm) using Welch PSD."""
    nyquist = 0.5 * fs
    low, high = 0.08 / nyquist, 2.0 / nyquist
    try:
        b, a = butter(2, [low, high], btype='band')
        filtered = filtfilt(b, a, resp_segment)
    except ValueError:
        return float('nan')

    nfft = max(len(filtered), int(round(fs * 120)))  # <= 0.5 bpm frequency bin resolution
    freqs, psd = welch(filtered, fs, nperseg=len(filtered), nfft=nfft, window='hamming')
    valid_idx = np.where((freqs >= min_hz) & (freqs <= max_hz))[0]
    if len(valid_idx) == 0:
        return float('nan')

    peak_freq_hz = freqs[valid_idx[np.argmax(psd[valid_idx])]]
    return float(peak_freq_hz * 60.0)  # Consistent unit: breaths per minute (bpm)


def extract_uci_bp_windows(
    records: Sequence[np.ndarray],
    fs_orig: float = 125.0,
    fs_target: float = 125.0,
    window_sec: float = 10.0,
    stride_sec: float = 10.0,
    sbp_bounds: Tuple[float, float] = (60.0, 250.0),
    dbp_bounds: Tuple[float, float] = (30.0, 180.0),
) -> Dict[str, Dict[str, np.ndarray]]:
    """Extract PPG windows and [SBP, DBP] labels from UCI Cuff-Less BP records.

    Each record in the UCI dataset has shape ``(3, L)`` with channels ``[PPG, ABP, ECG]``
    sampled at 125 Hz. Grouping output by recording index guarantees record-level
    train/val/test splitting with zero overlapping windows across splits.
    """
    window_samples = int(round(window_sec * fs_target))
    stride_samples = int(round(stride_sec * fs_target))
    data_by_record: Dict[str, Dict[str, np.ndarray]] = {}

    for rec_idx, rec in enumerate(records):
        rec = np.asarray(rec, dtype=np.float32)
        if rec.ndim != 2 or rec.shape[0] < 2:
            continue
        ppg = resample_signal(rec[0], fs_orig=fs_orig, fs_target=fs_target)
        abp = resample_signal(rec[1], fs_orig=fs_orig, fs_target=fs_target)

        if np.isnan(ppg).any() or np.isnan(abp).any():
            continue

        feats, labs = [], []
        for start in range(0, len(ppg) - window_samples + 1, stride_samples):
            ppg_win = ppg[start : start + window_samples]
            abp_win = abp[start : start + window_samples]
            sbp = float(np.max(abp_win))
            dbp = float(np.min(abp_win))

            if (
                sbp_bounds[0] <= sbp <= sbp_bounds[1]
                and dbp_bounds[0] <= dbp <= dbp_bounds[1]
                and (sbp - dbp) >= 10.0
                and np.std(ppg_win) > 1e-6
            ):
                feats.append(ppg_win)
                labs.append([sbp, dbp])

        if feats:
            data_by_record[f"rec_{rec_idx:05d}"] = {
                'features': np.asarray(feats, dtype=np.float32),
                'labels': np.asarray(labs, dtype=np.float32),
            }

    return data_by_record


def preprocess_physionet2017_records(
    signals: Sequence[np.ndarray],
    labels: Sequence[int],
    record_ids: Sequence[str],
    fs_orig: float = 300.0,
    fs_target: float = 125.0,
    window_sec: float = 10.0,
    stride_sec: float = 5.0,
    seed: int = 42,
):
    """Preprocess PhysioNet2017 with anti-aliased 300Hz->125Hz resampling & record-level splits.

    Avoids zero-padding to 61s and downsampling to ~20 Hz (which destroys QRS morphology).
    Returns train/val/test window arrays plus ``test_record_ids`` for recording-level aggregation.
    """
    from sklearn.model_selection import train_test_split

    window_len = int(round(window_sec * fs_target))
    stride_len = int(round(stride_sec * fs_target))

    indices = np.arange(len(signals))
    labels_arr = np.asarray(labels, dtype=np.int64)

    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.1, random_state=seed, stratify=labels_arr
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=(0.1 / 0.9), random_state=seed, stratify=labels_arr[train_val_idx]
    )

    def _build_split(split_indices):
        split_feats, split_labs, split_rids = [], [], []
        for idx in split_indices:
            sig = np.asarray(signals[idx], dtype=np.float32)
            if sig.ndim == 2 and sig.shape[0] > sig.shape[1]:
                sig = sig.T
            if sig.ndim == 2:
                sig = sig[0]
            sig_125 = resample_signal(sig, fs_orig=fs_orig, fs_target=fs_target)
            wins = slice_fixed_windows(sig_125, window_len=window_len, stride=stride_len, pad_short=True)
            for w in wins:
                split_feats.append(w[None, :])  # (1, window_len)
                split_labs.append(labels_arr[idx])
                split_rids.append(record_ids[idx])
        return (
            np.asarray(split_feats, dtype=np.float32),
            np.asarray(split_labs, dtype=np.int64),
            np.asarray(split_rids),
        )

    X_train, y_train, r_train = _build_split(train_idx)
    X_val, y_val, r_val = _build_split(val_idx)
    X_test, y_test, r_test = _build_split(test_idx)

    return {
        'train': (X_train, y_train, r_train),
        'val': (X_val, y_val, r_val),
        'test': (X_test, y_test, r_test),
    }


def filter_overlapping_mimic_subjects(
    pretrain_data: np.ndarray,
    pretrain_subject_ids: Sequence,
    excluded_subject_ids: Iterable,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Remove any pretraining recordings whose subject ID overlaps with downstream MIMIC/BIDMC cohorts.

    Note: PulseDB contains MIMIC-III and VitalDB subjects, while BIDMC and UCI Cuff-Less BP
    derive from MIMIC-II (which shares patients with MIMIC-III). Call this utility with
    known downstream MIMIC subject IDs before pretraining to prevent cross-dataset leakage.
    """
    pretrain_ids = np.asarray(pretrain_subject_ids)
    excluded_set = set(str(s).strip() for s in excluded_subject_ids)
    keep_mask = np.array([str(s).strip() not in excluded_set for s in pretrain_ids], dtype=bool)
    removed_count = int((~keep_mask).sum())
    return pretrain_data[keep_mask], pretrain_ids[keep_mask], removed_count


def save_split_arrays(output_dir: str, split_dict: dict):
    """Save train/val/test feature and label arrays (and optional record IDs) to ``output_dir``."""
    os.makedirs(output_dir, exist_ok=True)
    for split_name in ('train', 'val', 'test'):
        items = split_dict[split_name]
        feats, labs = items[0], items[1]
        np.save(os.path.join(output_dir, f'{split_name}_features.npy'), feats)
        np.save(os.path.join(output_dir, f'{split_name}_labels.npy'), labs)
        if len(items) >= 3 and items[2] is not None:
            np.save(os.path.join(output_dir, f'{split_name}_record_ids.npy'), items[2])
