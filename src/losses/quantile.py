import torch


def pinball_loss(
    pred_quantiles: torch.Tensor,
    target: torch.Tensor,
    quantiles: list[float],
    *,
    valid: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:

    q = torch.as_tensor(
        quantiles, dtype=pred_quantiles.dtype, device=pred_quantiles.device
    )
    diff = target.unsqueeze(-1) - pred_quantiles
    loss = torch.maximum(q * diff, (q - 1.0) * diff)
    if valid is None:
        per_example = loss.mean(dim=tuple(range(1, loss.ndim)))
    else:
        loss = loss * valid.unsqueeze(-1)
        denom = valid.sum(dim=tuple(range(1, valid.ndim))).clamp_min(1.0)
        per_example = loss.sum(dim=tuple(range(1, loss.ndim))) / (
            denom * len(quantiles)
        )
    if reduction == "none":
        return per_example
    if reduction == "mean":
        return per_example.mean()
    raise ValueError(f"unknown reduction {reduction!r}")


def crps_quantile_loss(
    predictions: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    quantiles: torch.Tensor,
) -> torch.Tensor:

    target = target.unsqueeze(1)
    valid = valid.unsqueeze(1)
    quantiles = quantiles.view(1, -1, 1)
    loss = 2.0 * torch.abs(
        (target - predictions)
        * ((target <= predictions).to(predictions.dtype) - quantiles)
    )
    return (loss * valid).mean(dim=-1).sum(dim=-1)
