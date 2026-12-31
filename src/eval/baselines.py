import numpy as np
from statsforecast.models import ARIMA, AutoETS, SeasonalNaive

from src.eval.suites import EvalSeries

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
LEVELS = [20, 40, 60, 80]
BASELINES = ("seasonal_naive", "ets", "arima")


ARIMA_ORDER = (1, 1, 1)
ARIMA_SEASONAL_ORDER = (0, 1, 1)


MIN_SEASONS = 2


MAX_SEASON = 24


def build_model(name: str, season_length: int):

    if name == "seasonal_naive":
        return SeasonalNaive(season_length=season_length)
    if name == "ets":
        model = "AAA" if season_length > 1 else "AAN"
        return AutoETS(season_length=season_length, model=model)
    if name == "arima":
        seasonal = ARIMA_SEASONAL_ORDER if season_length > 1 else (0, 0, 0)
        return ARIMA(
            order=ARIMA_ORDER,
            season_length=season_length,
            seasonal_order=seasonal,
        )
    raise ValueError(f"unknown baseline {name!r}, expected one of {BASELINES}")


def usable_period(name: str, item: EvalSeries, observed: int) -> int:

    period = int(item.period)
    if period < 2 or observed < MIN_SEASONS * period:
        return 1
    if name != "seasonal_naive" and period > MAX_SEASON:
        return 1
    return period


def forecast_series(name: str, item: EvalSeries, horizon: int) -> np.ndarray:

    history = np.asarray(item.history, dtype=np.float64)
    history = history[np.isfinite(history)]
    out = np.full((horizon, len(QUANTILES)), np.nan)
    if len(history) < 3:
        return out

    model = build_model(name, usable_period(name, item, len(history)))
    try:
        result = model.forecast(y=history, h=horizon, level=LEVELS)
    except (ValueError, ZeroDivisionError, RuntimeError, np.linalg.LinAlgError):
        return out

    out[:, QUANTILES.index(0.5)] = np.asarray(result["mean"], dtype=np.float64)
    for level in LEVELS:
        lower = (1.0 - level / 100.0) / 2.0
        out[:, QUANTILES.index(round(lower, 1))] = np.asarray(
            result[f"lo-{level}"], dtype=np.float64
        )
        out[:, QUANTILES.index(round(1.0 - lower, 1))] = np.asarray(
            result[f"hi-{level}"], dtype=np.float64
        )

    return np.sort(out, axis=1)


def forecast(name: str, series: list[EvalSeries], horizon: int) -> np.ndarray:

    return np.stack([forecast_series(name, item, horizon) for item in series])
