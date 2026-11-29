"""Render both Lorenz figures from a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from matplotlib.lines import Line2D

from train_synthetic_latent_sde import LatentSDE, plot_lorenz


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs")
    args = ap.parse_args()
    out = args.output_dir
    raw = np.load(out / "lorenz_1024.npz")
    times = raw["ts"]
    data = torch.tensor(raw["x"])
    ts = torch.tensor(times, dtype=torch.float32)
    checkpoint = torch.load(out / "latent_lorenz_checkpoint.pt", map_location="cpu", weights_only=False)
    context_dim = checkpoint["state_dict"]["context_net.weight"].shape[0]
    model = LatentSDE(data_dim=3, context_dim=context_dim)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    np.random.seed(5600)
    torch.manual_seed(5600)
    with torch.no_grad():
        plot_lorenz(model, data, ts, out / "latent_lorenz_figure.png")

    np.random.seed(5600)
    torch.manual_seed(5600)
    fig, axes = plt.subplots(3, 5, figsize=(16.5, 9), layout="constrained")
    coordinate_colors = ("#0072b2", "#d55e00", "#009e73")
    coordinate_names = ("$x$", "$y$", "$z$")
    for d, color in enumerate(coordinate_colors):
        axes[0, 0].plot(times, data[0, :, d], color=color, lw=1.4)
    axes[0, 0].set_title("(a) Training sequence 1")

    with torch.no_grad():
        for col in range(1, 5):
            one = data[col - 1:col].permute(1, 0, 2)
            sample = model.posterior_samples(one, ts, repeats=1)[:, 0]
            for d, color in enumerate(coordinate_colors):
                axes[0, col].plot(times, one[:, 0, d], color=color, ls="--", alpha=0.6, lw=1)
                axes[0, col].plot(times, sample[:, d], color=color, lw=1.4)
            axes[0, col].set_title(f"({chr(97 + col)}) Posterior draw, sequence {col}")

        for row, same in ((1, False), (2, True)):
            obs, latent = model.prior_samples(ts, samples=8, same_initial=same)
            for i in range(8):
                for d, color in enumerate(coordinate_colors):
                    axes[row, 0].plot(times, obs[:, i, d], color=color, lw=0.8, alpha=0.65)
                for d in range(4):
                    axes[row, d + 1].plot(times, latent[:, i, d], lw=0.9, alpha=0.85)
            state = "Shared" if same else "Independent"
            for col, ax in enumerate(axes[row]):
                label = "Prior output" if col == 0 else f"Latent coordinate {col}"
                ax.set_title(f"({chr(97 + 5 * row + col)}) {label}\n{state} initial state",
                             fontsize=10)
                ylabel = "Standardized coordinate" if col == 0 else rf"$z_{{t,{col}}}$"
                ax.set_ylabel(ylabel)

    coordinate_key = [Line2D([], [], color=color, label=name)
                      for color, name in zip(coordinate_colors, coordinate_names)]
    styles = [Line2D([], [], color="0.3", ls="--", label="Observed"),
              Line2D([], [], color="0.3", label="Posterior draw")]
    axes[0, 0].legend(handles=coordinate_key, fontsize=8, loc="upper right")
    axes[0, 1].legend(handles=styles, fontsize=8, loc="best")

    for ax in axes[0]:
        ax.set_ylabel("Standardized coordinate")
    for group in (list(axes[0]) + [axes[1, 0], axes[2, 0]], *axes[1:, 1:].T):
        lower = min(ax.get_ylim()[0] for ax in group)
        upper = max(ax.get_ylim()[1] for ax in group)
        for ax in group:
            ax.set_ylim(lower, upper)
    for ax in axes.flat:
        ax.set_xlabel("Time, $t$", fontsize=9)
        ax.set_xlim(times[0], times[-1])
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.2)
    fig.suptitle("Lorenz latent SDE (independent Appendix Figure 8 study)")
    fig.savefig(out / "latent_lorenz_extended_figure.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
