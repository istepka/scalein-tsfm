import numpy as np

from src.metrics.eval_losses import quantile_loss


def _check_stride(stride: int, horizon: int) -> None:
    if stride == horizon:
        raise ValueError(
            f"stride={stride} equals H={horizon}: windows are non-overlapping "
            "so each target date has exactly one forecast, and forecast "
            "stability is undefined"
        )
    if stride > horizon:
        raise ValueError(
            f"stride={stride} > H={horizon}: some target dates have no "
            "forecast coverage; review the stride used in this experiment"
        )


def reshape_windows_by_date(
    x: np.ndarray, stride: int, mask: np.ndarray | None = None
) -> np.ndarray:

    batch, n_windows, horizon, channels = x.shape
    n_dates = (n_windows - 1) * stride + horizon

    if mask is not None:
        x = np.where(mask == 0, np.nan, x)

    t_grid, h_grid = np.meshgrid(
        np.arange(n_windows), np.arange(horizon), indexing="ij"
    )
    date_grid = t_grid * stride + h_grid
    out = np.full((batch, n_dates, horizon, channels), np.nan)
    out[:, date_grid, h_grid, :] = x
    return out


def excess_volatility(
    targets: np.ndarray,
    preds: np.ndarray,
    quantiles: list[float],
    stride: int = 1,
    scaling: bool = True,
    mask: np.ndarray | None = None,
) -> float:

    batch, n_windows, horizon, channels, n_quantiles = preds.shape
    n_dates = (n_windows - 1) * stride + horizon
    _check_stride(stride, horizon)

    reshaped_preds = reshape_windows_by_date(
        preds.reshape(batch, n_windows, horizon, channels * n_quantiles),
        stride,
        mask=np.repeat(mask, n_quantiles, axis=-1) if mask is not None else None,
    )
    reshaped_y = reshape_windows_by_date(targets, stride)
    reshaped_mask = reshape_windows_by_date(mask, stride) if mask is not None else None

    older = reshaped_preds[:, :, stride:, :]
    newer = reshaped_preds[:, :, :-stride, :]

    n_pairs = horizon - stride
    pair_valid = (np.isfinite(older) & np.isfinite(newer)).astype(float)
    pair_valid = pair_valid.reshape(batch, n_dates, n_pairs, channels, n_quantiles)
    pair_mask = pair_valid[..., 0]
    if reshaped_mask is not None:
        pair_mask = pair_mask * np.logical_and(
            np.nan_to_num(reshaped_mask[:, :, stride:, :], nan=0.0),
            np.nan_to_num(reshaped_mask[:, :, :-stride, :], nan=0.0),
        ).astype(float)
    pair_mask = pair_mask * np.isfinite(reshaped_y[:, :, stride:, :]).astype(float)

    before = np.nan_to_num(older, nan=0.0).reshape(
        batch, n_dates, n_pairs, channels, n_quantiles
    )
    update = np.nan_to_num(newer, nan=0.0).reshape(
        batch, n_dates, n_pairs, channels, n_quantiles
    )
    reshaped_y = np.nan_to_num(reshaped_y[:, :, stride:, :], nan=0.0)

    mid = quantiles.index(0.5)
    update_median = update[..., mid]

    revision_cost = (
        quantile_loss(before, update_median, quantiles, pair_mask, None) / n_quantiles
    )
    accuracy_before = (
        quantile_loss(before, reshaped_y, quantiles, pair_mask, None) / n_quantiles
    )
    accuracy_update = (
        quantile_loss(update, reshaped_y, quantiles, pair_mask, None) / n_quantiles
    )

    ev = (revision_cost - (accuracy_before - accuracy_update)).sum()
    if not scaling:
        return float(ev)
    return float(ev / ((np.abs(reshaped_y) * pair_mask).sum() + 1e-8))


def forecast_percentage_change(
    preds: np.ndarray,
    stride: int = 1,
    scaling: bool = True,
    mask: np.ndarray | None = None,
) -> float:

    horizon = preds.shape[2]
    _check_stride(stride, horizon)

    reshaped = reshape_windows_by_date(preds, stride, mask=mask)
    before = reshaped[:, :, stride:, :]
    update = reshaped[:, :, :-stride, :]

    num = np.abs(update - before)
    den = np.abs(update) + np.abs(before) + 1e-8
    return float(200.0 * np.nanmean(num / den if scaling else num))
