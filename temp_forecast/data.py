from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SeriesData:
    values: np.ndarray  # shape: [T, D]; D>=1 with temp at index target_col
    timestamps: Optional[np.ndarray] = None


class SlidingWindowDataset(Dataset):
    def __init__(
        self,
        series: np.ndarray,
        lookback: int,
        horizon: int,
        target_col: int = 0,
    ) -> None:
        assert series.ndim == 2, "series must be 2D [T, D]"
        self.series = series.astype(np.float32)
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.target_col = int(target_col)
        self.length = max(0, len(self.series) - lookback - horizon + 1)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        x = self.series[idx : idx + self.lookback]
        y = self.series[
            idx + self.lookback : idx + self.lookback + self.horizon, self.target_col
        ]
        return torch.from_numpy(x), torch.from_numpy(y)


# --- Lightweight scaler (StandardScaler equivalent) ---
@dataclass
class SimpleStandardScaler:
    mean_: np.ndarray
    scale_: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "SimpleStandardScaler":
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean_=mean.astype(np.float32), scale_=std.astype(np.float32))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean_) / self.scale_).astype(np.float32)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return (values * self.scale_ + self.mean_).astype(np.float32)


# --- CSV loading utilities without pandas ---

def _try_float(s: str) -> Optional[float]:
    try:
        return float(s)
    except Exception:
        return None


def load_series_from_csv(
    csv_path: str,
    value_columns: Optional[List[str]] = None,
    time_column: Optional[str] = None,
) -> SeriesData:
    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        raise ValueError("CSV file is empty")

    header: Optional[List[str]] = None
    first = rows[0]
    has_header = any(_try_float(cell) is None for cell in first)
    data_rows = rows[1:] if has_header else rows
    if has_header:
        header = first

    # Determine column indices to use
    numeric_indices: List[int]
    if value_columns and header:
        name_to_idx = {name: i for i, name in enumerate(header)}
        numeric_indices = [name_to_idx[c] for c in value_columns if c in name_to_idx]
    else:
        # pick columns where first data row parses as float
        if not data_rows:
            raise ValueError("CSV has header but no data rows")
        numeric_indices = [i for i, cell in enumerate(data_rows[0]) if _try_float(cell) is not None]

    # Build numeric matrix
    values_list: List[List[float]] = []
    timestamps: Optional[List[str]] = None
    ts_idx: Optional[int] = None
    if time_column and header and time_column in header:
        ts_idx = header.index(time_column)
        timestamps = []

    for r in data_rows:
        if len(r) == 0:
            continue
        row_vals: List[float] = []
        for i in numeric_indices:
            v = _try_float(r[i])
            if v is None:
                # skip row if non-numeric in numeric column
                row_vals = []
                break
            row_vals.append(v)
        if row_vals:
            values_list.append(row_vals)
            if ts_idx is not None:
                timestamps.append(r[ts_idx])

    if not values_list:
        raise ValueError("No numeric data found in CSV")

    values = np.array(values_list, dtype=np.float32)
    ts_array = np.array(timestamps) if timestamps is not None else None
    return SeriesData(values=values, timestamps=ts_array)


# --- Synthetic data ---

def generate_synthetic_series(
    length: int = 365 * 4,
    daily_amp: float = 8.0,
    yearly_amp: float = 12.0,
    noise_std: float = 1.0,
    seed: int = 42,
) -> SeriesData:
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    daily = daily_amp * np.sin(2 * np.pi * t / 24.0)
    yearly = yearly_amp * np.sin(2 * np.pi * t / 365.0)
    baseline = 15.0
    temp = baseline + daily + yearly + rng.normal(0.0, noise_std, size=length)
    # extra features: hour-of-day and day-of-year encoded as sin/cos
    hour = t % 24
    day = t % 365
    hour_sin, hour_cos = np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0)
    day_sin, day_cos = np.sin(2 * np.pi * day / 365.0), np.cos(2 * np.pi * day / 365.0)
    values = np.stack([temp, hour_sin, hour_cos, day_sin, day_cos], axis=1).astype(np.float32)
    return SeriesData(values=values, timestamps=t)


@dataclass
class ScaledData:
    values: np.ndarray
    scaler: SimpleStandardScaler


def fit_scale_series(values: np.ndarray) -> ScaledData:
    scaler = SimpleStandardScaler.fit(values)
    scaled = scaler.transform(values)
    return ScaledData(values=scaled.astype(np.float32), scaler=scaler)


def transform_series(values: np.ndarray, scaler: SimpleStandardScaler) -> np.ndarray:
    return scaler.transform(values).astype(np.float32)


def inverse_transform_targets(
    y_pred: np.ndarray, scaler: SimpleStandardScaler, target_col: int = 0
) -> np.ndarray:
    n = y_pred.shape[0]
    d = scaler.mean_.shape[0]
    tmp = np.zeros((n, d), dtype=np.float32)
    tmp[:, target_col] = y_pred
    inv = scaler.inverse_transform(tmp)
    return inv[:, target_col]
