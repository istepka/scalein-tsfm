import sys
from pathlib import Path

import numpy as np

from src.plotting.core.loss_space import (
    plot_global_nmse,
    plot_grad_magnitude,
    plot_nmse_four_panel,
    plot_nmse_panels,
    plot_nmse_subfigures,
    plot_setup_legend,
)

SETUP_LABELS = ["normalized", "original", "original_equalvar", "original_gradmatch"]
SERIES_LABELS = {
    "var1": r"$\sigma$",
    "var10": r"$\sqrt{10}\sigma$",
    "var100": r"$10\sigma$",
}

if len(sys.argv) < 2:
    raise SystemExit("usage: replot_metrics <output_dir> [zoom1,zoom2,...]")
out_dir = Path(sys.argv[1])
zoom_windows = [
    int(w)
    for w in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["200", "500", "2000"])
]
band = "std"

results, names = {}, None
for label in SETUP_LABELS:
    data = np.load(out_dir / f"metrics_{label}.npz")
    names = [SERIES_LABELS[str(name)] for name in data["names"]]
    step, nmse, gnmse, grad = (
        list(data["step"]),
        data["nmse"],
        data["global_nmse"],
        data["grad_mag"],
    )
    histories = [
        {
            "step": step,
            "nmse": list(nmse[s]),
            "global_nmse": list(gnmse[s]),
            "grad_mag": list(grad[s]),
        }
        for s in range(nmse.shape[0])
    ]
    results[label] = {"histories": histories}


variants = [("log", "", None)]
variants += [("linear", f"_linear_{w}", (0, w)) for w in zoom_windows]
for yscale, suffix, xlim in variants:
    plot_nmse_panels(
        results,
        names,
        ["normalized", "original"],
        ["Normalized-space loss", "Original-space loss"],
        band,
        out_dir / f"nmse_core{suffix}.png",
        yscale=yscale,
        xlim=xlim,
    )
    plot_nmse_panels(
        results,
        names,
        ["original_equalvar", "original_gradmatch"],
        ["Original + equal variance", "Original + grad-norm matched"],
        band,
        out_dir / f"nmse_controls{suffix}.png",
        yscale=yscale,
        xlim=xlim,
    )
    plot_global_nmse(
        results,
        SETUP_LABELS,
        band,
        out_dir / f"nmse_global{suffix}.png",
        yscale=yscale,
        xlim=xlim,
    )
plot_grad_magnitude(results, names, band, out_dir / "grad_magnitude.png")
plot_grad_magnitude(
    results, names, band, out_dir / "grad_magnitude_linear.png", yscale="linear"
)
plot_nmse_subfigures(results, names, band, out_dir)
paper_dir = out_dir.parent / f"{out_dir.name}_paper"
paper_dir.mkdir(parents=True, exist_ok=True)
plot_nmse_subfigures(
    results,
    names,
    band,
    paper_dir,
    paper=True,
)
plot_nmse_four_panel(
    results,
    names,
    band,
    paper_dir / "nmse_four_panel.png",
)
plot_global_nmse(
    results,
    SETUP_LABELS,
    band,
    paper_dir / "nmse_global_linear_2000.png",
    paper=True,
    yscale="linear",
    xlim=(0, 2000),
    show_legend=False,
)
plot_grad_magnitude(
    results,
    names,
    band,
    paper_dir / "grad_magnitude.png",
    paper=True,
    show_legend=False,
)
plot_setup_legend(paper_dir / "setup_shared_legend.png", paper=True)
print(f"replotted nMSE figures in {out_dir} (linear zooms {zoom_windows})")
