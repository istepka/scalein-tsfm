from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from neuralforecast.losses.pytorch import MAE
from neuralforecast.models import PatchTST

from src.data.gifteval import window_index as wi
from src.models import normalization

PATCHTST_REVISION = "neuralforecast>=3.1.0 (neuralforecast.models.PatchTST)"


class PatchTSTNormalization(normalization.BackboneNormalization):
    normalized_condition = "patchtst_normalized"
    original_condition = "patchtst_original"

    def __init__(self, eps: float = 1e-5):
        super().__init__(
            normalization.FlooredStdScheme(correction=0, minimum_scale=eps)
        )

    def disable(self, model: PatchTST) -> None:

        model.model.revin = False


CONDITIONS = PatchTSTNormalization.conditions()


@dataclass(frozen=True)
class PatchTSTConfig:
    context_length: int
    prediction_length: int
    patch_len: int
    stride: int
    encoder_layers: int
    n_heads: int
    hidden_size: int
    linear_hidden_size: int
    dropout: float
    fc_dropout: float
    head_dropout: float
    attn_dropout: float
    eps: float
    grad_clip_norm: float


def build_patchtst_model(config: PatchTSTConfig, seed: int) -> PatchTST:
    generator_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        model = PatchTST(
            h=config.prediction_length,
            input_size=config.context_length,
            patch_len=config.patch_len,
            stride=config.stride,
            encoder_layers=config.encoder_layers,
            n_heads=config.n_heads,
            hidden_size=config.hidden_size,
            linear_hidden_size=config.linear_hidden_size,
            dropout=config.dropout,
            fc_dropout=config.fc_dropout,
            head_dropout=config.head_dropout,
            attn_dropout=config.attn_dropout,
            revin=False,
            revin_affine=False,
            revin_subtract_last=False,
            loss=MAE(),
            scaler_type="identity",
            random_seed=seed,
            enable_checkpointing=False,
            logger=False,
        )

        PatchTSTNormalization(config.eps).disable(model)
        return model
    finally:
        torch.random.set_rng_state(generator_state)


@dataclass
class PatchTSTBatch:
    context: torch.Tensor
    context_valid: torch.Tensor
    target: torch.Tensor
    target_valid: torch.Tensor
    dataset: np.ndarray
    domain: np.ndarray
    frequency: np.ndarray
    scale: torch.Tensor

    def to(self, device: str) -> "PatchTSTBatch":
        return PatchTSTBatch(
            context=self.context.to(device),
            context_valid=self.context_valid.to(device),
            target=self.target.to(device),
            target_valid=self.target_valid.to(device),
            dataset=self.dataset,
            domain=self.domain,
            frequency=self.frequency,
            scale=self.scale.to(device),
        )


def make_batch(
    window_index: wi.WindowIndex,
    rows: pd.DataFrame,
    cache: wi.SeriesCache,
    config: PatchTSTConfig,
    *,
    scale_assignment: str | None = None,
    b_low: float = 1.0,
    b_high: float = 10.0,
) -> PatchTSTBatch:
    if window_index.config.context_length != config.context_length:
        raise ValueError(
            "window index context_length must equal the model's context_length "
            f"({window_index.config.context_length} != {config.context_length})"
        )
    if window_index.config.prediction_length != config.prediction_length:
        raise ValueError(
            "window index prediction_length must equal the model's "
            f"prediction_length ({window_index.config.prediction_length} != "
            f"{config.prediction_length})"
        )
    context_length = config.context_length
    horizon = config.prediction_length
    contexts = np.zeros((len(rows), context_length), dtype=np.float32)
    context_valid = np.zeros((len(rows), context_length), dtype=np.float32)
    targets = np.zeros((len(rows), horizon), dtype=np.float32)
    target_valid = np.zeros((len(rows), horizon), dtype=np.float32)
    scales = np.ones(len(rows), dtype=np.float32)

    for i, (_, row) in enumerate(rows.iterrows()):
        window = window_index.window_values(row, cache)
        context = window[:context_length]
        target = window[context_length : context_length + horizon]
        ctx_valid = ~np.isnan(context)
        tgt_valid = ~np.isnan(target)
        context = np.nan_to_num(context, nan=0.0)
        target = np.nan_to_num(target, nan=0.0)

        if scale_assignment is not None:
            b = window_index.scale_for(row, scale_assignment, b_low, b_high)
            mean = row["context_mean"]
            std = row["context_std"]
            context[ctx_valid] = b * (context[ctx_valid] - mean) / std
            context[~ctx_valid] = 0.0
            target[tgt_valid] = b * (target[tgt_valid] - mean) / std
            target[~tgt_valid] = 0.0
            scales[i] = b

        contexts[i] = context
        context_valid[i] = ctx_valid
        targets[i] = target
        target_valid[i] = tgt_valid

    return PatchTSTBatch(
        context=torch.from_numpy(contexts),
        context_valid=torch.from_numpy(context_valid),
        target=torch.from_numpy(targets),
        target_valid=torch.from_numpy(target_valid),
        dataset=rows["dataset"].to_numpy(),
        domain=rows["domain"].to_numpy(),
        frequency=rows["frequency"].to_numpy(),
        scale=torch.from_numpy(scales),
    )


def run_model(
    model: PatchTST, batch: PatchTSTBatch, config: PatchTSTConfig
) -> tuple[torch.Tensor, normalization.TransformStats]:

    backbone = PatchTSTNormalization(config.eps)
    z_context, stats = backbone.transform_input(batch.context, batch.context_valid)

    forecast_out = model({"insample_y": z_context.unsqueeze(-1)})
    return forecast_out.squeeze(-1), stats


@dataclass
class PatchTSTForwardResult:
    mse_per_example: torch.Tensor
    loss_per_example: torch.Tensor
    normalized_mse: torch.Tensor
    mase: torch.Tensor
    degenerate: torch.Tensor
    original_point_forecast: torch.Tensor


def forward(
    model: PatchTST,
    batch: PatchTSTBatch,
    condition: str,
    config: PatchTSTConfig,
) -> PatchTSTForwardResult:
    module = PatchTSTNormalization(config.eps).module(condition)

    normalized_out, stats = run_model(model, batch, config)
    original_out = stats.inverse(normalized_out)

    base_scale = stats.scale / batch.scale
    degenerate = base_scale <= stats.scheme.scale_floor * (1.0 + 1e-6)

    predictions, target = module.transform_target_and_output(
        normalized_out, batch.target, stats
    )
    mse = pointwise.masked_mse(
        predictions, target, batch.target_valid, reduction="none"
    )

    normalized_target = stats.forward(batch.target)
    normalized_mse = pointwise.masked_mse(
        normalized_out, normalized_target, batch.target_valid, reduction="none"
    )
    original_mae = pointwise.masked_mae(
        original_out, batch.target, batch.target_valid, reduction="none"
    )
    periods = torch.as_tensor(
        [seasonality.seasonal_period(f) for f in batch.frequency],
        device=batch.target.device,
    )
    naive_mae = forecast.seasonal_naive_mae(batch.context, batch.context_valid, periods)

    nan = torch.tensor(float("nan"), device=batch.target.device)
    return PatchTSTForwardResult(
        mse_per_example=mse,
        loss_per_example=mse,
        normalized_mse=torch.where(degenerate, nan, normalized_mse),
        mase=torch.where(degenerate, nan, original_mae / naive_mae),
        degenerate=degenerate,
        original_point_forecast=original_out,
    )


def training_step_metrics(
    model: PatchTST,
    batch: PatchTSTBatch,
    condition: str,
    config: PatchTSTConfig,
    optimizer: torch.optim.Optimizer,
    grad_clip_norm: float,
) -> dict:
    optimizer.zero_grad(set_to_none=True)
    result = forward(model, batch, condition, config)
    keep = ~result.degenerate
    if not bool(keep.any()):
        raise RuntimeError("every window in the batch has a degenerate scale")
    loss = result.loss_per_example[keep].mean()
    gradient_metrics = gradients.backward_with_safe_gradient_clipping(
        loss,
        model.parameters(),
        grad_clip_norm,
        tracked_parameters=model.model.head.parameters(),
    )
    optimizer.step()

    return {
        "loss": float(loss.detach()),
        "loss_per_example": result.loss_per_example.detach().cpu().numpy(),
        "mse_per_example": result.mse_per_example.detach().cpu().numpy(),
        "output_head_grad_norm": gradient_metrics["tracked_norm_before_clip"],
        "total_grad_norm_before_clip": gradient_metrics["total_norm_before_clip"],
        "total_grad_norm_after_clip": gradient_metrics["total_norm_after_clip"],
        "clipped": gradient_metrics["clipped"],
        "step_skipped": False,
        "degenerate_frac": float(result.degenerate.float().mean()),
        "dataset": batch.dataset,
        "domain": batch.domain,
        "frequency": batch.frequency,
    }


@dataclass
class PatchTSTForecaster:
    model: PatchTST
    config: PatchTSTConfig
    device: str
    context_length: int
    horizon: int
    quantiles: list[float]

    def predict(
        self, context: np.ndarray, valid: np.ndarray, freqs: list[str]
    ) -> np.ndarray:
        if context.shape[1] != self.context_length:
            raise ValueError(
                f"context is {context.shape[1]} wide, expected {self.context_length}"
            )
        batch_size = context.shape[0]
        batch = PatchTSTBatch(
            context=torch.from_numpy(context.astype(np.float32)),
            context_valid=torch.from_numpy(valid.astype(np.float32)),
            target=torch.zeros(batch_size, self.horizon),
            target_valid=torch.zeros(batch_size, self.horizon),
            dataset=np.empty(batch_size, dtype=object),
            domain=np.empty(batch_size, dtype=object),
            frequency=np.asarray(freqs, dtype=object),
            scale=torch.ones(batch_size),
        ).to(self.device)

        with torch.no_grad():
            normalized, stats = run_model(self.model, batch, self.config)
            original = stats.inverse(normalized)
        return original.unsqueeze(-1).float().cpu().numpy()


def build_forecaster(cfg, checkpoint_path, device: str) -> PatchTSTForecaster:
    model_config = PatchTSTConfig(**OmegaConf.to_container(cfg.patchtst, resolve=True))
    model = build_patchtst_model(model_config, seed=cfg.seed)
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return PatchTSTForecaster(
        model=model,
        config=model_config,
        device=device,
        context_length=model_config.context_length,
        horizon=model_config.prediction_length,
        quantiles=[0.5],
    )


from omegaconf import OmegaConf

from src.data import seasonality
from src.losses import pointwise
from src.metrics import forecast
from src.training import gradients
