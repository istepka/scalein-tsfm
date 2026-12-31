from pathlib import Path

import matplotlib.pyplot as plt

from src.plotting.core import COLORS, mean_ci, seed_metric_curves


def main() -> None:
    fig, axis = plt.subplots(figsize=(3.5, 2.1), layout="constrained")
    for condition, label in (
        ("normalized", "ScaleIn"),
        ("original", "ScaleCon"),
    ):
        histories = []
        for seed in range(4):
            histories.append(
                Path("outputs/tsfm/moment")
                / f"seed{seed}_moment_{condition}_natural/history.json"
            )
        steps, values = seed_metric_curves(histories, "dataset_median")
        assert steps[-1] == 60_000
        mean, lower, upper = mean_ci(values)
        axis.plot(steps, mean, label=label, color=COLORS[condition], linewidth=1.4)
        axis.fill_between(
            steps, lower, upper, color=COLORS[condition], alpha=0.15, linewidth=0
        )
    axis.set_xlim(0, 60_000)
    axis.set_xticks([0, 20_000, 40_000, 60_000], ["0", "20k", "40k", "60k"])
    axis.set_xlabel("Training updates", fontsize=9)
    axis.set_ylabel("Median reconstruction MASE", fontsize=9)
    axis.tick_params(labelsize=8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, fontsize=8, loc="upper right")
    output = Path("outputs/tsfm/moment/reconstruction.pdf")
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    main()
