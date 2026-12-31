import sys
from pathlib import Path

import numpy as np

from src.plotting.core.loss_space import plot_forecast_evolution

if len(sys.argv) < 2:
    raise SystemExit("usage: replot_forecasts <output_dir>")
out_dir = Path(sys.argv[1])
paper_dir = out_dir.parent / f"{out_dir.name}_paper"
paper_dir.mkdir(parents=True, exist_ok=True)
columns = [0, 10, 50, 100, 500, 30000]

titles = {
    "normalized": "Forecast evolution — normalized-space loss",
    "original": "Forecast evolution — original-space loss",
}
for label, title in titles.items():
    data = np.load(out_dir / f"forecast_data_{label}.npz")
    history = {
        "forecast_steps": list(data["steps"]),
        "forecast_pred": list(data["pred"]),
        "probe_context": data["context"],
        "probe_target": data["target"],
    }
    names = list(data["names"])
    plot_forecast_evolution(
        history, names, title, columns, out_dir / f"forecast_evolution_{label}.png"
    )
    plot_forecast_evolution(
        history,
        names,
        title,
        columns,
        paper_dir / f"forecast_evolution_{label}.png",
        paper=True,
    )
    print(f"replotted {label}")
