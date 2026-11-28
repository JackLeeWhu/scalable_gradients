"""Check whether the paper-sized decoder can represent individual MoCap frames.

This is a frame autoencoder diagnostic, not a sequence forecaster or latent SDE.
Only training sequences update weights; validation selects the checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch
from torch import nn


ROOT = Path(__file__).parent


class FrameAutoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(50, 30), nn.Softplus(),
                                     nn.Linear(30, 30), nn.Softplus(), nn.Linear(30, 6))
        self.decoder = nn.Sequential(nn.Linear(6, 30), nn.Softplus(),
                                     nn.Linear(30, 30), nn.Softplus(), nn.Linear(30, 100))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))[..., :50]


def main() -> None:
    torch.manual_seed(5600)
    np.random.seed(5600)
    torch.set_num_threads(1)
    raw = loadmat(ROOT / "data" / "mocap35.mat")
    arrays = [raw[key].astype(np.float32).reshape(-1, 50)
              for key in ("Xtr", "Xval", "Xtest")]
    train, val, test = [torch.tensor(x) for x in arrays]
    model = FrameAutoencoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_val, best_step = float("inf"), 0
    best_state = None
    history = []
    for step in range(1, 1501):
        idx = torch.randint(len(train), (512,))
        optimizer.zero_grad()
        loss = (model(train[idx]) - train[idx]).square().mean()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0:
            with torch.no_grad():
                score = float((model(val) - val).square().mean())
            history.append({"step": step, "validation_mse": score})
            if score < best_val:
                best_val, best_step = score, step
                best_state = {key: value.detach().clone()
                              for key, value in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    with torch.no_grad():
        result = {
            "purpose": "Per-frame decoder capacity check, not forecasting",
            "train_frames": len(train), "validation_frames": len(val),
            "test_frames": len(test),
            "latent_dimensions": 6,
            "decoder_architecture": "6 -> Softplus(30) -> Softplus(30) -> 100; first 50 outputs are means",
            "best_step": best_step,
            "validation_mse": best_val,
            "train_mse": float((model(train) - train).square().mean()),
            "test_mse": float((model(test) - test).square().mean()),
            "history": history,
        }
    output = ROOT / "outputs" / "mocap_decoder_capacity_probe.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
