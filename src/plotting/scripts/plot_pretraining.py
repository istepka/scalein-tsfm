from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.plotting.core import COLORS, mean_ci
from src.plotting.core.tsfm_runs import load_histories, per_dataset_curves

ROOT = Path("outputs/tsfm")
MODELS = {
    "chronos2": "Chronos-2",
    "moirai2": "Moirai 2.0",
    "timesfm": "TimesFM 2.5",
    "patchtst": "PatchTST",
}
METRICS = ("Median MASE", "Variance of MASE", "Pooled MASE")


def main():
    figures = [
        plt.subplots(1, 4, figsize=(10, 2.6), layout="constrained") for _ in METRICS
    ]
    for column, (model, title) in enumerate(MODELS.items()):
        for condition, label in (("normalized", "ScaleIn"), ("original", "ScaleCon")):
            paths = [
                next(
                    (ROOT / model).glob(
                        f"seed{seed}_*_{condition}_natural/history.json"
                    )
                )
                for seed in range(4)
            ]
            histories = load_histories(paths, end_step=500000)
            steps, _, values = per_dataset_curves(histories)
            curves = (
                np.median(values, axis=2),
                np.var(values, axis=2),
                np.array(
                    [
                        [report["pooled_mase"] for report in history["reports"]]
                        for history in histories
                    ]
                ),
            )
            for (_, axes), curve in zip(figures, curves):
                axis = axes[column]
                mean, lower, upper = mean_ci(curve)
                axis.plot(steps, mean, label=label, color=COLORS[condition])
                axis.fill_between(
                    steps, lower, upper, color=COLORS[condition], alpha=0.15
                )
                axis.set(title=title, xlabel="Updates")
    for (figure, axes), metric in zip(figures, METRICS):
        axes[0].set_ylabel(metric)
        axes[-1].legend()
        figure.savefig(ROOT / (metric.lower().replace(" ", "_") + ".pdf"))


if __name__ == "__main__":
    main()
