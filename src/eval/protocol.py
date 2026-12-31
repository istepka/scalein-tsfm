from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

FORECAST_MODELS = ("timesfm", "chronos2", "moirai2", "patchtst")


@runtime_checkable
class Forecaster(Protocol):
    quantiles: list[float]
    context_length: int
    horizon: int

    def predict(
        self, context: np.ndarray, valid: np.ndarray, freqs: list[str]
    ) -> np.ndarray: ...


def build_forecaster(cfg, checkpoint_path: Path, device: str) -> Forecaster:

    from src.models import chronos2, moirai2, patchtst, timesfm

    modules = {
        "timesfm": timesfm,
        "chronos2": chronos2,
        "moirai2": moirai2,
        "patchtst": patchtst,
    }
    if cfg.model not in modules:
        raise ValueError(
            f"model {cfg.model!r} has no forecaster; the harness scores "
            f"{FORECAST_MODELS} (MOMENT reconstructs rather than forecasts)"
        )
    return modules[cfg.model].build_forecaster(cfg, checkpoint_path, device)
