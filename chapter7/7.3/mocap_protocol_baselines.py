"""Cheap, leakage-free checks of the 3-frame-to-297-frame MoCap task.

These are data baselines, not latent SDEs. All choices are made on validation
sequences before the held-out test data are scored.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).parent


def mse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean((pred[:, 3:] - truth[:, 3:]) ** 2))


def nearest_start(train: np.ndarray, query: np.ndarray, neighbors: int) -> np.ndarray:
    distances = np.mean((query[:, None, :3] - train[None, :, :3]) ** 2,
                        axis=(2, 3))
    selected = np.argsort(distances, axis=1)[:, :neighbors]
    weights = 1.0 / np.maximum(np.take_along_axis(distances, selected, axis=1), 1e-8)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.einsum("bk,bktf->btf", weights, train[selected])


def ridge_forecast(train: np.ndarray, query: np.ndarray, alpha: float) -> np.ndarray:
    xtr = train[:, :3].reshape(len(train), -1)
    xq = query[:, :3].reshape(len(query), -1)
    ytr = train.reshape(len(train), -1)
    xmean, ymean = xtr.mean(axis=0), ytr.mean(axis=0)
    xc = xtr - xmean
    scale = np.sqrt(np.mean(np.sum(xc * xc, axis=1)))
    xc, xq = xc / scale, (xq - xmean) / scale
    gram = xc @ xc.T
    coefficient = np.linalg.solve(gram + alpha * np.eye(len(train)), ytr - ymean)
    return (xq @ xc.T @ coefficient + ymean).reshape(len(query), 300, 50)


def pca_linear_dynamics(train: np.ndarray, query: np.ndarray, basis: np.ndarray,
                        rank: int, order: int, alpha: float) -> np.ndarray:
    """Fit a ridge-regularized latent AR model and roll out from query's first 3 frames."""
    mean = train.reshape(-1, 50).mean(axis=0)
    projection = basis[:, :rank]
    z_train, z_query = [(array - mean) @ projection for array in (train, query)]
    features = np.concatenate([
        np.concatenate([*[seq[order - 1 - lag:299 - lag] for lag in range(order)],
                        np.ones((300 - order, 1))], axis=1)
        for seq in z_train
    ])
    targets = np.concatenate([seq[order:] for seq in z_train])
    penalty = np.diag([1.0] * (order * rank) + [0.0])
    weights = np.linalg.solve(features.T @ features + alpha * penalty,
                              features.T @ targets)
    forecast = np.zeros_like(z_query)
    forecast[:, :3] = z_query[:, :3]
    for frame in range(3, 300):
        past = [forecast[:, frame - 1 - lag] for lag in range(order)]
        current = np.concatenate([*past, np.ones((len(query), 1))], axis=1)
        forecast[:, frame] = current @ weights
        if not np.all(np.isfinite(forecast[:, frame])) or \
                np.abs(forecast[:, frame]).max() > 1e6:
            return np.full_like(query, np.inf)
    return forecast @ projection.T + mean


def main() -> None:
    raw = loadmat(ROOT / "data" / "mocap35.mat")
    train, val, test = [raw[key].astype(np.float64)
                        for key in ("Xtr", "Xval", "Xtest")]
    candidates: list[tuple[str, np.ndarray]] = []
    test_predictors: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    for k in (1, 2, 4, 8, 16):
        name = f"nearest_start_k{k}"
        candidates.append((name, nearest_start(train, val, k)))
        test_predictors[name] = lambda query, k=k: nearest_start(train, query, k)
    for alpha in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
        name = f"ridge_alpha_{alpha:g}"
        candidates.append((name, ridge_forecast(train, val, alpha)))
        test_predictors[name] = lambda query, alpha=alpha: ridge_forecast(train, query, alpha)
    mean = train.reshape(-1, 50).mean(axis=0)
    _, _, vt = np.linalg.svd(train.reshape(-1, 50) - mean, full_matrices=False)
    basis = vt.T
    for order in (1, 2, 3):
        for rank in (4, 6, 8, 12, 20):
            for alpha in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
                name = f"pca_ar{order}_rank{rank}_alpha{alpha:g}"
                candidates.append((name, pca_linear_dynamics(
                    train, val, basis, rank, order, alpha)))
                test_predictors[name] = lambda query, rank=rank, order=order, alpha=alpha: \
                    pca_linear_dynamics(train, query, basis, rank, order, alpha)
    validation = {name: mse(pred_val, val) for name, pred_val in candidates}
    selected = min(validation, key=validation.get)
    selected_test_mse = mse(test_predictors[selected](test), test)
    reference = {
        "zero": float(np.mean(test[:, 3:] ** 2)),
        "hold_third_frame": float(np.mean((test[:, 2:3] - test[:, 3:]) ** 2)),
        "train_mean_trajectory": mse(np.broadcast_to(train.mean(axis=0), test.shape), test),
    }
    result = {
        "task": "First 3 frames -> remaining 297 frames, 50 coordinates",
        "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "selection_rule": "Minimum validation MSE; test data excluded from selection",
        "validation_candidates": validation,
        "selected": selected,
        "selected_validation_mse": validation[selected],
        "selected_test_mse": selected_test_mse,
        "test_reference_scores": reference,
    }
    output = ROOT / "outputs" / "mocap_protocol_baselines.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
