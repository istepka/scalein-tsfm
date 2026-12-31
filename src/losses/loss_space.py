import torch


def normalize_target(target: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    return (target - a) / b


def compute_loss(
    mode: str,
    pred: torch.Tensor,
    z_target: torch.Tensor,
    b: torch.Tensor,
    arcsinh: bool,
) -> torch.Tensor:

    if arcsinh:
        if mode == "normalized":
            residual = pred - torch.asinh(z_target)
        elif mode == "original":
            residual = b * (torch.sinh(pred) - z_target)
        elif mode == "original_over_b":
            residual = torch.sinh(pred) - z_target
        else:
            raise ValueError(f"unknown loss mode: {mode}")
    elif mode == "normalized":
        residual = pred - z_target
    elif mode == "original":
        residual = b * (pred - z_target)
    else:
        raise ValueError(f"unknown loss mode without arcsinh: {mode}")
    return residual.pow(2).mean()
