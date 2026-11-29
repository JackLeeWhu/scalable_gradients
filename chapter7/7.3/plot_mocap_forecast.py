"""Plot the selected test sequence on the original motion-capture scale."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_forecast(observed, forecast_mean, coordinates, samples: int, title: str,
                  output: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.3), sharex=True, layout="constrained")
    last_frame = observed.shape[0] - 1
    for panel, ax, coord in zip("abc", axes, coordinates):
        ax.plot(observed[:, coord], color="#263746", lw=1.4, label="Observed")
        ax.plot(forecast_mean[:, coord], color="#bd520f", lw=1.4, ls="--",
                label=f"Forecast mean ({samples} draws)")
        ax.axvspan(-0.5, 2.5, color="#777777", alpha=0.15, label="Input frames 0–2")
        ax.axvline(2.5, color="#666666", lw=0.8, ls=":")
        ax.set_title(f"({panel}) Coordinate {coord + 1}", loc="left", fontsize=10)
        ax.set_ylabel("Value (data units)")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.015),
                   ncols=3, fontsize=9, frameon=False)
    axes[-1].set_xlabel("Frame index (zero-based)")
    axes[-1].set_xlim(-1, last_frame + 3)
    axes[-1].set_xticks([*np.arange(0, last_frame - 15, 50), last_frame])
    fig.suptitle(title)
    fig.savefig(output, dpi=200)
    plt.close(fig)
