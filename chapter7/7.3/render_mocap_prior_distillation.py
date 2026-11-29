"""Plot local drift fit against validation rollout for the prior diagnostic."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).parent
RUN = ROOT / "outputs" / "mocap_diagnostics" / "window_curriculum_fixedstd1_distilled_prior"


def main() -> None:
    report = json.loads((RUN / "report.json").read_text())["distillation"]
    rows = report["history"]
    fig, (before_after, rollout) = plt.subplots(
        1, 2, figsize=(11, 4.2), layout="constrained",
        gridspec_kw={"width_ratios": [1, 2]})
    bars = before_after.bar(["Before fitting", "Selected checkpoint"],
                            [rows[0]["validation_prior_mse"], report["best_validation_prior_mse"]],
                            color=["#8a8e91", "#c55c2e"])
    before_after.set(ylabel="Validation MSE (squared data units)",
                     title="(a) 297-frame prior forecast")
    before_after.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    before_after.margins(y=0.15)
    right = rollout.twinx()
    fit_rows = [row for row in rows if "drift_mse" in row]
    rollout.plot([row["step"] for row in fit_rows],
                 [row["validation_prior_mse"] for row in fit_rows],
                 "o-", color="#c55c2e", label="Validation prior forecast MSE")
    right.plot([row["step"] for row in fit_rows],
               [row["drift_mse"] for row in fit_rows],
               "s--", color="#2b7184", label="Training drift MSE")
    rollout.axvline(report["best_step"], color="#666666", linestyle=":", linewidth=1.2,
                   label=f'Selected update ({report["best_step"]})')
    rollout.set(xlabel="Prior-fitting updates", title="(b) Training drift fit and validation rollout")
    rollout.set_ylabel("Validation MSE (squared data units)", color="#a1431f")
    right.set_ylabel("Training drift MSE (squared drift units)", color="#2b7184")
    rollout.margins(y=0.30)
    right.margins(y=0.18)
    rollout.tick_params(axis="y", colors="#a1431f")
    right.tick_params(axis="y", colors="#2b7184")
    handles_left, labels_left = rollout.get_legend_handles_labels()
    handles_right, labels_right = right.get_legend_handles_labels()
    rollout.legend(handles_left + handles_right, labels_left + labels_right,
                   fontsize=8, loc="upper right")
    fig.savefig(RUN / "prior_distillation_tradeoff.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
