import torch


def per_sample_nmse(z_pred: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:

    return (z_pred - z_target).pow(2).mean(dim=1)


def seasonal_naive_mae(
    context: torch.Tensor,
    valid: torch.Tensor,
    periods: torch.Tensor,
    *,
    floor: float = 1e-8,
) -> torch.Tensor:

    length = context.shape[1]
    idx = torch.arange(length, device=context.device).unsqueeze(0)
    lag = periods.clamp_min(1)
    lag = torch.where(lag >= length, torch.ones_like(lag), lag).unsqueeze(1)
    src = idx - lag
    gather_idx = src.clamp_min(0)
    lagged = torch.gather(context, 1, gather_idx)
    lagged_valid = torch.gather(valid, 1, gather_idx)
    pair_valid = valid * lagged_valid * (src >= 0).to(valid.dtype)
    ae = (context - lagged).abs() * pair_valid
    denom = pair_valid.sum(dim=1)
    naive = ae.sum(dim=1) / denom.clamp_min(1.0)
    unusable = (denom < 1.0) | (naive < floor)
    return naive.masked_fill(unusable, float("nan"))
