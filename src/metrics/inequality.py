import numpy as np


def gini_coefficient(values: np.ndarray) -> float:

    x = np.asarray(values, dtype=np.float64)
    if np.any(x < 0):
        raise ValueError(
            "gini_coefficient requires non-negative values (errors/losses)"
        )
    n = x.shape[0]
    if n <= 1:
        return 0.0
    if x.sum() == 0:
        return 0.0
    x_sorted = np.sort(x)
    index = np.arange(1, n + 1, dtype=np.float64)
    return float(
        (2.0 * np.sum(index * x_sorted)) / (n * x_sorted.sum()) - (n + 1.0) / n
    )


def dispersion_metrics(per_source_error: dict[str, float]) -> dict:

    values = np.array(list(per_source_error.values()), dtype=np.float64)
    values = values[np.isfinite(values)]
    return {
        "gini": gini_coefficient(values),
        "unweighted_mean": float(values.mean()) if values.size else float("nan"),
        "n_sources": int(values.size),
    }


def pooled_mean(per_example_error: np.ndarray) -> float:

    return float(np.nanmean(per_example_error))


def group_mean_by_source(
    per_example_error: np.ndarray, source_ids: np.ndarray
) -> dict[str, float]:

    out: dict[str, float] = {}
    source_ids = np.asarray(source_ids)
    for source in np.unique(source_ids):
        values = per_example_error[source_ids == source]
        usable = values[np.isfinite(values)]
        out[str(source)] = float(usable.mean()) if usable.size else float("nan")
    return out


def group_median_by_source(
    per_example_error: np.ndarray, source_ids: np.ndarray
) -> dict[str, float]:

    out: dict[str, float] = {}
    source_ids = np.asarray(source_ids)
    for source in np.unique(source_ids):
        values = per_example_error[source_ids == source]
        usable = values[np.isfinite(values)]
        out[str(source)] = float(np.median(usable)) if usable.size else float("nan")
    return out
