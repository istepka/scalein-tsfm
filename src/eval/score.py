import numpy as np

from src.eval.predict import Forecasts, RollingForecasts
from src.eval.suites import EvalSeries
from src.metrics import accuracy, stability


def seasonal_naive(
    series: list[EvalSeries], horizon: int, n_quantiles: int
) -> np.ndarray:

    out = np.empty((len(series), horizon, n_quantiles))
    steps = np.arange(horizon)
    for i, item in enumerate(series):
        history = item.history
        period = item.period if item.period < len(history) else 1
        period = max(period, 1)
        out[i] = np.repeat(
            history[len(history) - period + (steps % period)][:, None],
            n_quantiles,
            axis=1,
        )
    return out


def score(
    forecasts: Forecasts, series: list[EvalSeries] | None = None
) -> dict[str, np.ndarray]:

    naive_mae = None
    if series is not None:
        naive_mae = accuracy.ragged_seasonal_naive_mae(
            [item.history for item in series], forecasts.periods
        )
    return accuracy.per_series_metrics(
        forecasts.values,
        forecasts.actual,
        forecasts.actual_mask,
        forecasts.history,
        forecasts.history_mask,
        forecasts.quantiles,
        forecasts.periods,
        naive_mae=naive_mae,
    )


def score_stability(rolling: RollingForecasts) -> dict[str, float]:

    median = rolling.values[..., rolling.quantiles.index(0.5)]
    return {
        "excess_volatility": stability.excess_volatility(
            rolling.actual,
            rolling.values,
            rolling.quantiles,
            stride=rolling.stride,
            mask=rolling.mask,
        ),
        "sfpc": stability.forecast_percentage_change(
            median, stride=rolling.stride, mask=rolling.mask
        ),
    }


def summarize(
    forecasts: Forecasts, per_series: dict[str, np.ndarray]
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:

    pooled = accuracy.pool(per_series)
    subsets = np.asarray(forecasts.subsets)
    by_subset = {}
    for name in sorted(set(forecasts.subsets)):
        rows = subsets == name
        by_subset[name] = accuracy.pool({k: v[rows] for k, v in per_series.items()})
    return pooled, by_subset
