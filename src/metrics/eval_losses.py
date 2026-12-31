import numpy as np


def quantile_loss(
    preds: np.ndarray,
    targets: np.ndarray,
    quantiles: list[float],
    mask: np.ndarray | None = None,
    aggregate: str | None = "sum",
) -> np.ndarray | float:

    q = np.asarray(quantiles, dtype=preds.dtype).reshape(*([1] * (preds.ndim - 1)), -1)
    diff = targets[..., None] - preds
    loss = 2.0 * np.abs(diff * ((diff <= 0.0).astype(preds.dtype) - q))
    if mask is not None:
        loss = loss * mask[..., None]

    if aggregate is None:
        return loss
    if aggregate == "sum":
        return float(loss.sum())
    if aggregate == "mean":
        per_position = loss.sum(axis=-1)
        if mask is None:
            return float(per_position.mean())
        return float(per_position.sum() / max(float(mask.sum()), 1.0))
    raise ValueError(f"unknown aggregate {aggregate!r}")


def weighted_quantile_loss(
    preds: np.ndarray,
    targets: np.ndarray,
    quantiles: list[float],
    mask: np.ndarray | None = None,
) -> float:

    total = quantile_loss(preds, targets, quantiles, mask, aggregate="sum")
    denom = np.abs(targets) if mask is None else np.abs(targets) * mask
    return float(total / len(quantiles) / max(float(denom.sum()), 1e-8))
