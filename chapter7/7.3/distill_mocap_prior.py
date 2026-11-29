"""Diagnostic teacher-to-prior drift fitting for a saved MoCap latent SDE.

The posterior, encoder, decoder, and diffusion are frozen. Prior drift alone is
regressed on posterior trajectories from training sequences. Validation prior
forecast MSE selects a checkpoint; the held-out test set is never loaded here.
This is a two-stage optimization extension, not the paper's ELBO training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch
import torchsde

from diagnose_mocap import DiagnosticMocapSDE


ROOT = Path(__file__).parent


def make_model(settings: dict) -> DiagnosticMocapSDE:
    return DiagnosticMocapSDE(
        settings["q_logvar"], settings["observation_logvar"],
        settings["fixed_observation_std"], not settings["no_time_input"],
        settings.get("max_observation_std"),
        settings.get("likelihood_time_average", False),
        settings.get("vectorized_diffusion", False),
        settings.get("time_scale", 1.0),
    )


@torch.no_grad()
def teacher_pairs(model: DiagnosticMocapSDE, xs: torch.Tensor,
                  ts: torch.Tensor, samples: int, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    qmean, qlogstd, ctx = model.encode(xs)
    batch = xs.size(1)
    z0 = qmean.repeat(samples, 1) + qlogstd.exp().repeat(samples, 1) * \
        torch.randn(samples * batch, 6)
    model._ctx = ctx.repeat(samples, 1)
    zs = torchsde.sdeint(model, z0, ts, dt=dt, method="euler")
    t_input = (ts[:, None, None] / model.time_scale).expand(len(ts), z0.size(0), 1)
    features = torch.cat((zs, t_input), dim=-1).reshape(-1, 7)
    targets = torch.stack([model.f(t, z) for t, z in zip(ts, zs)]).reshape(-1, 6)
    return features, targets


@torch.no_grad()
def validation_mse(model: DiagnosticMocapSDE, xs: torch.Tensor,
                   ts: torch.Tensor, samples: int, dt: float) -> float:
    state = torch.random.get_rng_state()
    torch.manual_seed(15601)
    pred = model.predict(xs, ts, samples, dt, drift="prior")
    torch.random.set_rng_state(state)
    return float((pred[3:] - xs[3:, None]).square().mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source_run", type=Path)
    ap.add_argument("--name", default="distilled_prior")
    ap.add_argument("--teacher-samples", type=int, default=16)
    ap.add_argument("--iterations", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--learning-rate", type=float, default=0.001)
    ap.add_argument("--validation-samples", type=int, default=5)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(5601)
    np.random.seed(5601)
    source = args.source_run.resolve()
    original = json.loads((source / "report.json").read_text())
    settings = original["settings"]
    if settings["frames"] != 300 or settings["no_time_input"]:
        raise ValueError("This diagnostic expects the 300-frame, time-input model")
    mat = loadmat(ROOT / "data" / "mocap35.mat")
    train = torch.tensor(mat["Xtr"].astype(np.float32)).permute(1, 0, 2).contiguous()
    val = torch.tensor(mat["Xval"].astype(np.float32)).permute(1, 0, 2).contiguous()
    ts = torch.arange(300, dtype=torch.float32) * settings["observation_dt"]
    model = make_model(settings)
    model.load_state_dict(torch.load(source / "mocap_diagnostic_checkpoint.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()
    features, targets = teacher_pairs(model, train, ts, args.teacher_samples, settings["dt"])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.prior_net.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(model.prior_net.parameters(), lr=args.learning_rate)
    destination = source.parent / args.name
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = destination / "mocap_diagnostic_checkpoint.pt"
    best_validation = validation_mse(model, val, ts, args.validation_samples, settings["dt"])
    best_step = 0
    torch.save(model.state_dict(), checkpoint)
    history = [{"step": 0, "validation_prior_mse": best_validation}]
    for step in range(1, args.iterations + 1):
        index = torch.randint(len(features), (args.batch_size,))
        optimizer.zero_grad()
        loss = (model.prior_net(features[index]) - targets[index]).square().mean()
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == args.iterations:
            score = validation_mse(model, val, ts, args.validation_samples, settings["dt"])
            entry = {"step": step, "drift_mse": float(loss.detach()),
                     "validation_prior_mse": score}
            history.append(entry)
            print(entry, flush=True)
            if score < best_validation:
                best_validation, best_step = score, step
                torch.save(model.state_dict(), checkpoint)
    report = {
        "settings": settings,
        "distillation": {
            "source_run": str(source.relative_to(ROOT)),
            "teacher_samples_per_train_sequence": args.teacher_samples,
            "training_pairs": len(features), "iterations": args.iterations,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "validation_samples": args.validation_samples,
            "selection_rule": "Minimum prior-drift forecast MSE on validation sequences",
            "best_step": best_step, "best_validation_prior_mse": best_validation,
            "history": history,
        },
    }
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"best_step": best_step,
                      "best_validation_prior_mse": best_validation}, indent=2))


if __name__ == "__main__":
    main()
