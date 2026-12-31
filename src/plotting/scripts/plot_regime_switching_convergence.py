from pathlib import Path

import numpy as np

from src.plotting.core.loss_space import plot_nmse_four_panel

SETUP_LABELS = ["normalized", "original", "original_equalvar", "original_gradmatch"]
SCALE_LABELS = {
    "var1": r"$\sigma$",
    "var10": r"$\sqrt{10}\sigma$",
    "var100": r"$10\sigma$",
}
RUN_ROOT = Path("outputs/synthetic")
RUNS = {
    "sgd": RUN_ROOT / "regime_switching_sgd",
    "adam": RUN_ROOT / "regime_switching_adam",
    "swap_sgd": RUN_ROOT / "regime_switching_swap_sgd",
    "swap_adam": RUN_ROOT / "regime_switching_swap_adam",
}
OUTPUT = Path("outputs/synthetic")


def main() -> None:
    for name, run_dir in RUNS.items():
        results, names = {}, None
        for label in SETUP_LABELS:
            data = np.load(run_dir / f"metrics_{label}.npz")

            names = [SCALE_LABELS[str(n).split("_")[1]] for n in data["names"]]
            results[label] = {
                "histories": [
                    {
                        "step": list(data["step"]),
                        "nmse": list(data["nmse"][s]),
                        "global_nmse": list(data["global_nmse"][s]),
                    }
                    for s in range(data["nmse"].shape[0])
                ]
            }
        out_dir = OUTPUT / f"regime_switching_convergence_{name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_nmse_four_panel(results, names, "std", out_dir / "nmse_four_panel.png")
        print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
