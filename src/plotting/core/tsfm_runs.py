import json
from pathlib import Path

import numpy as np

from src.plotting.core.palette import PRIMARY, SECONDARY

COLORS = {"normalized": SECONDARY, "original": PRIMARY}
LABELS = {"normalized": "Normalized-space loss", "original": "Original-space loss"}
LOSS_SPACES = ("normalized", "original")


def load_histories(paths: list[Path], end_step: int | None = None) -> list[dict]:

    histories = [json.loads(path.read_text()) for path in paths]
    steps = histories[0]["step"]
    assert all(history["step"] == steps for history in histories)
    if end_step is not None:
        assert all(history["step"][-1] == end_step for history in histories)
    return histories


def final_dataset_mase(path: Path, end_step: int = 30_000) -> dict[str, float]:
    history = json.loads(path.read_text())
    assert history["step"][-1] == end_step
    return history["reports"][-1]["mase"]["dataset"]["per_source_mean_error"]


def metric_values(history: dict, metric: str) -> np.ndarray:
    if metric == "global_mean":
        return np.asarray(
            [report["pooled_mase"] for report in history["reports"]], dtype=float
        )
    if metric == "dataset_median":
        return np.asarray(
            [
                np.median(
                    list(report["mase"]["dataset"]["per_source_mean_error"].values())
                )
                for report in history["reports"]
            ],
            dtype=float,
        )
    raise ValueError(f"unknown metric {metric!r}")


def seed_metric_curves(paths: list[Path], metric: str) -> tuple[np.ndarray, np.ndarray]:

    histories = load_histories(paths)
    steps = np.asarray(histories[0]["step"])
    values = np.asarray([metric_values(history, metric) for history in histories])
    return steps, values


def per_dataset_curves(
    histories: list[dict],
) -> tuple[np.ndarray, list[str], np.ndarray]:

    steps = np.asarray(histories[0]["step"])
    datasets = sorted(
        histories[0]["reports"][0]["mase"]["dataset"]["per_source_mean_error"]
    )
    values = np.asarray(
        [
            [
                [
                    report["mase"]["dataset"]["per_source_mean_error"][dataset]
                    for dataset in datasets
                ]
                for report in history["reports"]
            ]
            for history in histories
        ],
        dtype=float,
    )
    return steps, datasets, values


def capped_gini(values: np.ndarray) -> float:

    cap = np.percentile(values, 90)
    capped = np.sort(np.minimum(values, cap))
    ranks = np.arange(1, capped.size + 1)
    return float(
        np.sum((2 * ranks - capped.size - 1) * capped) / (capped.size * capped.sum())
    )
