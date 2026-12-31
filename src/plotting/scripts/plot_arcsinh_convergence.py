from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.plotting.core.loss_space import _nmse_curve, _save

SCALE_LABELS = {
    "var1": r"$\sigma$",
    "var10": r"$\sqrt{10}\sigma$",
    "var100": r"$10\sigma$",
}
RUN_ROOT = Path("outputs/synthetic")

OUTPUT = Path("outputs/synthetic")


def load(run_dir: Path, setup: str) -> tuple[list[dict], list[str]]:
    data = np.load(run_dir / f"metrics_{setup}.npz")
    names = [SCALE_LABELS[str(n)] for n in data["names"]]
    histories = [
        {
            "step": list(data["step"]),
            "nmse": list(data["nmse"][s]),
            "global_nmse": list(data["global_nmse"][s]),
        }
        for s in range(data["nmse"].shape[0])
    ]
    return histories, names


def main() -> None:
    plain = "config_adam"
    arcsinh = "arcsinh_synthetic_adam"
    panels = [
        ("(a) ScaleIn", plain, "normalized"),
        ("(b) ScaleCon", plain, "original"),
        ("(c) ScaleIn + arcsinh", arcsinh, "normalized"),
        ("(d) ScaleCon + arcsinh", arcsinh, "original"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.85), sharey=True)
    for index, (axis, (title, run, setup)) in enumerate(zip(axes, panels)):
        histories, names = load(RUN_ROOT / run, setup)
        _nmse_curve(
            axis,
            histories,
            names,
            "std",
            title=None,
            show_ylabel=False,
            show_legend=False,
            yscale="linear",
            xlim=(0, 200),
        )
        axis.set_title(title, fontsize=7, pad=4)
        axis.set_xlabel("Training step", fontsize=7)
        axis.tick_params(labelsize=6, labelleft=index == 0)
    axes[0].set_ylabel("nMSE", fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        fontsize=7,
        frameon=False,
    )
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.25, top=0.72, wspace=0.12)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _save(fig, OUTPUT / "arcsinh_convergence_adam.png", paper=True)
    print(f"wrote {OUTPUT}/arcsinh_convergence_adam")


if __name__ == "__main__":
    main()
