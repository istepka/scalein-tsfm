from pathlib import Path

import matplotlib.pyplot as plt
from hydra import compose, initialize

from src.data.loss_space import RegimeSwitchingDataset
from src.plotting.core import bottom_legend, save_figure
from src.plotting.core.figures import apply_paper_style
from src.plotting.core.palette import CATEGORICAL_ORDER

N_BLOCKS = 3
SERIES = 0
OUTPUT = Path("outputs/synthetic/regime_switching_series")


def main() -> None:
    apply_paper_style()
    with initialize(version_base=None, config_path="../../../conf"):
        cfg = compose(config_name="regime_switching")
    _, standardized, block_category = RegimeSwitchingDataset.build_series(
        cfg, train=True
    )[SERIES]
    regime_length = cfg.data.regime_length

    scale_labels = {1: r"$\sigma$", 10: r"$\sqrt{10}\sigma$", 100: r"$10\sigma$"}
    names = [scale_labels[round(c.scale**2 / 2)] for c in cfg.data.categories]

    fig, axis = plt.subplots(figsize=(5.4, 1.9))
    labelled = set()
    for block, c in enumerate(block_category[:N_BLOCKS]):
        c = int(c)
        span = slice(block * regime_length, (block + 1) * regime_length)
        steps = range(span.start, span.stop)
        axis.plot(
            steps,
            standardized[span],
            color=CATEGORICAL_ORDER[c],
            linewidth=0.9,
            label=names[c] if c not in labelled else None,
        )
        if block > 0:
            axis.axvline(span.start, color="0.6", linewidth=0.7, linestyle="--")
        if c not in labelled:
            weight = standardized[span].std() ** 2
            axis.text(
                (span.start + span.stop) / 2,
                3.0,
                f"$b^2={weight:.2f}$",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        labelled.add(c)
    axis.set_ylabel("Z-scored value", fontsize=7)
    axis.set_ylim(-3.6, 4.2)
    axis.set_xlabel("Time step", fontsize=7)
    axis.set_xlim(0, N_BLOCKS * regime_length)
    axis.tick_params(labelsize=6.5)
    axis.grid(axis="x", visible=False)
    handles, labels = axis.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: names.index(labels[i]))
    bottom_legend(fig, [handles[i] for i in order], [labels[i] for i in order], ncol=3)
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.35, top=0.98)
    save_figure(fig, OUTPUT)


if __name__ == "__main__":
    main()
