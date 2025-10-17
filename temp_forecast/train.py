from __future__ import annotations

import argparse
import os
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from rich.progress import Progress

from .data import (
    SlidingWindowDataset,
    fit_scale_series,
    generate_synthetic_series,
    load_series_from_csv,
)
from .model import LSTMForecaster, ModelConfig
from .utils import ensure_dir, save_pickle, set_global_seed


def create_dataloaders(
    series: np.ndarray,
    lookback: int,
    horizon: int,
    batch_size: int,
    val_ratio: float,
    seed: int,
):
    scaled = fit_scale_series(series)
    dataset = SlidingWindowDataset(scaled.values, lookback=lookback, horizon=horizon)
    if len(dataset) < 10:
        raise RuntimeError("Not enough samples. Increase lookback/horizon or series length.")
    val_size = max(1, int(len(dataset) * val_ratio))
    train_size = len(dataset) - val_size
    g = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=g)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, scaled


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    criterion = nn.MSELoss()
    total_loss, count = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            total_loss += loss.item() * xb.size(0)
            count += xb.size(0)
    return total_loss / max(1, count)


def train(
    csv: str | None,
    out_dir: str,
    lookback: int = 48,
    horizon: int = 24,
    batch_size: int = 64,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.1,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    epochs: int = 30,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    ensure_dir(out_dir)
    set_global_seed(seed)

    if csv:
        sd = load_series_from_csv(csv)
    else:
        sd = generate_synthetic_series()
    series = sd.values.astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, scaled = create_dataloaders(
        series, lookback, horizon, batch_size, val_ratio, seed
    )

    config = ModelConfig(
        input_size=scaled.values.shape[1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        horizon=horizon,
    )
    model = LSTMForecaster(config).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    patience = 5
    patience_ctr = 0

    with Progress() as progress:
        task = progress.add_task("training", total=epochs)
        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss, seen = 0.0, 0
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)
                seen += xb.size(0)

            val_loss = evaluate(model, val_loader, device)
            train_loss = epoch_loss / max(1, seen)
            progress.advance(task, 1)
            progress.log(f"epoch {epoch} train={train_loss:.4f} val={val_loss:.4f}")

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {"model": model.state_dict(), "config": asdict(config)}
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    progress.log("early stopping")
                    break

    # save artifacts
    model_path = os.path.join(out_dir, "model.pt")
    scaler_path = os.path.join(out_dir, "scaler.pkl")
    meta_path = os.path.join(out_dir, "meta.pkl")

    if best_state is None:
        best_state = {"model": model.state_dict(), "config": asdict(config)}

    torch.save(best_state, model_path)
    save_pickle(scaled.scaler, scaler_path)
    save_pickle({
        "lookback": lookback,
        "horizon": horizon,
        "val_ratio": val_ratio,
        "seed": seed,
    }, meta_path)

    return {
        "model_path": model_path,
        "scaler_path": scaler_path,
        "meta_path": meta_path,
        "best_val": best_val,
    }


def main():
    p = argparse.ArgumentParser(description="Train LSTM temperature forecaster")
    p.add_argument("--csv", type=str, default=None, help="Path to CSV with numeric columns")
    p.add_argument("--out", type=str, default="artifacts", help="Output directory")
    p.add_argument("--lookback", type=int, default=48)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--hidden_size", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    res = train(
        csv=args.csv,
        out_dir=args.out,
        lookback=args.lookback,
        horizon=args.horizon,
        batch_size=args.batch_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(res)


if __name__ == "__main__":
    main()
