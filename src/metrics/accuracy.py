import numpy as np

from src.metrics.eval_losses import quantile_loss

SIGMA_FLOOR = 1e-8


def context_scale(
    history: np.ndarray, history_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:

    counts = history_mask.sum(axis=1)
    mu = np.where(
        counts > 0, (history * history_mask).sum(axis=1) / np.maximum(counts, 1), np.nan
    )
    centered = (history - mu[:, None]) * history_mask
    var = np.where(
        counts > 1, (centered**2).sum(axis=1) / np.maximum(counts - 1, 1), np.nan
    )
    sigma = np.sqrt(var)
    return mu, np.where(sigma > SIGMA_FLOOR, sigma, np.nan)


def seasonal_naive_mae(
    history: np.ndarray, history_mask: np.ndarray, periods: np.ndarray
) -> np.ndarray:

    length = history.shape[1]
    valid_counts = history_mask.sum(axis=1)
    lag = np.where(periods >= np.maximum(valid_counts, 1), 1, np.maximum(periods, 1))

    idx = np.arange(length)[None, :]
    src = idx - lag[:, None]
    gather = np.clip(src, 0, None)
    lagged = np.take_along_axis(history, gather, axis=1)
    lagged_mask = np.take_along_axis(history_mask, gather, axis=1)

    pair = history_mask * lagged_mask * (src >= 0)
    total = (np.abs(history - lagged) * pair).sum(axis=1)
    denom = pair.sum(axis=1)
    mae = np.where(denom > 0, total / np.maximum(denom, 1), np.nan)
    return np.where(mae > SIGMA_FLOOR, mae, np.nan)


def ragged_seasonal_naive_mae(
    histories: list[np.ndarray], periods: np.ndarray
) -> np.ndarray:

    out = np.empty(len(histories))
    for i, history in enumerate(histories):
        observed = np.isfinite(history)
        count = int(observed.sum())
        lag = int(periods[i]) if int(periods[i]) < count else 1
        lag = max(lag, 1)
        if count <= lag:
            out[i] = np.nan
            continue
        current, lagged = history[lag:], history[:-lag]
        pair = np.isfinite(current) & np.isfinite(lagged)
        if not pair.any():
            out[i] = np.nan
            continue
        mae = float(np.abs(current[pair] - lagged[pair]).mean())
        out[i] = mae if mae > SIGMA_FLOOR else np.nan
    return out


def per_series_metrics(
    forecasts: np.ndarray,
    targets: np.ndarray,
    target_mask: np.ndarray,
    history: np.ndarray,
    history_mask: np.ndarray,
    quantiles: list[float],
    periods: np.ndarray,
    naive_mae: np.ndarray | None = None,
) -> dict[str, np.ndarray]:

    if forecasts.shape[:2] != targets.shape:
        raise ValueError(
            f"forecasts {forecasts.shape} and targets {targets.shape} disagree"
        )
    if len(periods) != targets.shape[0]:
        raise ValueError(f"{len(periods)} periods for {targets.shape[0]} series")

    median = forecasts[..., quantiles.index(0.5)]
    counts = np.maximum(target_mask.sum(axis=1), 1)
    error = (median - targets) * target_mask

    mae = np.abs(error).sum(axis=1) / counts
    mse = (error**2).sum(axis=1) / counts

    _, sigma = context_scale(history, history_mask)

    naive = (
        np.asarray(naive_mae)
        if naive_mae is not None
        else seasonal_naive_mae(history, history_mask, np.asarray(periods))
    )

    nonzero = target_mask * (np.abs(targets) > 0)
    ape = np.where(nonzero > 0, np.abs(error) / np.maximum(np.abs(targets), 1e-12), 0.0)
    ape_counts = nonzero.sum(axis=1)
    mape = np.where(
        ape_counts > 0, 100.0 * ape.sum(axis=1) / np.maximum(ape_counts, 1), np.nan
    )

    smape_den = np.abs(median) + np.abs(targets)
    smape_terms = np.where(
        smape_den > 0, 2.0 * np.abs(error) / np.maximum(smape_den, 1e-12), 0.0
    )
    smape = 100.0 * (smape_terms * target_mask).sum(axis=1) / counts

    crps = np.array(
        [
            quantile_loss(
                forecasts[i : i + 1],
                targets[i : i + 1],
                quantiles,
                target_mask[i : i + 1],
                aggregate="mean",
            )
            for i in range(targets.shape[0])
        ]
    )
    abs_target = (np.abs(targets) * target_mask).sum(axis=1)
    wql_total = quantile_loss(
        forecasts, targets, quantiles, target_mask, aggregate=None
    ).sum(axis=(1, 2)) / len(quantiles)
    wql = np.where(abs_target > 0, wql_total / np.maximum(abs_target, 1e-12), np.nan)

    return {
        "mae": mae,
        "mse": mse,
        "nmse": mse / sigma**2,
        "mase": mae / naive,
        "mape": mape,
        "smape": smape,
        "crps": crps,
        "wql": wql,
        "wql_num": wql_total,
        "wql_den": abs_target,
        "mape_coverage": ape_counts / counts,
    }


def pool(per_series: dict[str, np.ndarray]) -> dict[str, float]:

    ratios = {
        name.removesuffix("_num")
        for name in per_series
        if name.endswith("_num") and f"{name.removesuffix('_num')}_den" in per_series
    }
    halves = {f"{name}_num" for name in ratios} | {f"{name}_den" for name in ratios}

    out = {}
    for name, values in per_series.items():
        if name in halves or name in ratios:
            continue
        finite = np.isfinite(values)
        out[name] = float(np.nanmean(values[finite])) if finite.any() else float("nan")
        out[f"{name}_n"] = int(finite.sum())

    for name in sorted(ratios):
        numerator = np.asarray(per_series[f"{name}_num"], dtype=float)
        denominator = np.asarray(per_series[f"{name}_den"], dtype=float)
        usable = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0)
        total = float(denominator[usable].sum())
        out[name] = (
            float(numerator[usable].sum() / total) if total > 0 else float("nan")
        )
        out[f"{name}_n"] = int(usable.sum())
    return out
