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
    before_after.bar(["Before", "Selected"],
                     [rows[0]["validation_prior_mse"], report["best_validation_prior_mse"]],
                     color=["#8a8e91", "#c55c2e"])
    before_after.set(ylabel="297-frame validation MSE",
                     title="Prior forecast improvement")
    before_after.text(1, report["best_validation_prior_mse"] + 2,
                      f'{report["best_validation_prior_mse"]:.2f}',
                      ha="center", fontsize=9)
    right = rollout.twinx()
    fit_rows = [row for row in rows if "drift_mse" in row]
    rollout.plot([row["step"] for row in fit_rows],
                 [row["validation_prior_mse"] for row in fit_rows],
                 "o-", color="#c55c2e", label="Validation prior forecast MSE")
    right.plot([row["step"] for row in fit_rows],
               [row["drift_mse"] for row in fit_rows],
               "s--", color="#2b7184", label="Training drift MSE")
    rollout.axvline(report["best_step"], color="#666666", linestyle=":", linewidth=1.2)
    rollout.set(xlabel="Prior-fitting updates", ylabel="297-frame validation MSE",
                title="Local fit versus long-horizon forecast", ylim=(12, 21))
    right.set_ylabel("Training drift MSE")
    handles_left, labels_left = rollout.get_legend_handles_labels()
    handles_right, labels_right = right.get_legend_handles_labels()
    rollout.legend(handles_left + handles_right, labels_left + labels_right,
                   fontsize=8, loc="upper right")
    fig.savefig(RUN / "prior_distillation_tradeoff.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
