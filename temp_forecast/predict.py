from __future__ import annotations

import argparse
import os
from typing import Optional

import numpy as np
import torch

from .data import inverse_transform_targets, transform_series
from .model import LSTMForecaster, ModelConfig
from .utils import load_pickle


def load_model(artifacts_dir: str, device: torch.device):
    state = torch.load(os.path.join(artifacts_dir, "model.pt"), map_location=device)
    config = ModelConfig(**state["config"])  # type: ignore[arg-type]
    model = LSTMForecaster(config)
    model.load_state_dict(state["model"])  # type: ignore[typeddict-item]
    model.to(device)
    model.eval()
    scaler = load_pickle(os.path.join(artifacts_dir, "scaler.pkl"))
    meta = load_pickle(os.path.join(artifacts_dir, "meta.pkl"))
    return model, scaler, meta


def predict_next(
    artifacts: str,
    recent_series: np.ndarray,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, scaler, meta = load_model(artifacts, device)
    lookback = int(meta["lookback"])  # expect [L, D]
    horizon = int(meta["horizon"])  # output length
    if recent_series.shape[0] < lookback:
        raise ValueError(f"recent_series needs at least {lookback} steps")

    x = recent_series[-lookback:]
    x_scaled = transform_series(x, scaler)
    x_t = torch.from_numpy(x_scaled.astype(np.float32)).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_scaled = model(x_t).cpu().numpy().reshape(-1)
    pred = inverse_transform_targets(pred_scaled, scaler, target_col=0)
    assert pred.shape[0] == horizon
    return pred


def main():
    p = argparse.ArgumentParser(description="Predict next horizon temperatures")
    p.add_argument("--artifacts", type=str, default="artifacts")
    p.add_argument("--series_npy", type=str, required=True, help="Path to .npy with shape [T, D]")
    args = p.parse_args()

    series = np.load(args.series_npy)
    pred = predict_next(args.artifacts, series)
    print(pred.tolist())


if __name__ == "__main__":
    main()
