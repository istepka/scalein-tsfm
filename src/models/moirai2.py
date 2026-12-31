from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from src.data.gifteval import window_index as wi
from src.models import normalization
from src.models.vendor.moirai2 import Moirai2Module

MOIRAI2_REVISION = "uni2ts==2.0.0 (vendored, see src/models/vendor/moirai2/REVISION)"


class Moirai2Normalization(normalization.BackboneNormalization):
    normalized_condition = "moirai2_normalized"
    original_condition = "moirai2_original"

    def __init__(self, minimum_scale: float = 1e-5):
        super().__init__(
            normalization.FlooredStdScheme(correction=1, minimum_scale=minimum_scale)
        )

    @classmethod
    def from_model(cls, model: Moirai2Module) -> "Moirai2Normalization":

        return cls(minimum_scale=model.scaler.minimum_scale)

    def disable(self, model: Moirai2Module) -> None:
        from src.models.vendor.moirai2.packed_scaler import PackedNOPScaler

        minimum_scale = model.scaler.minimum_scale
        model.scaler = PackedNOPScaler()
        model.scaler.minimum_scale = minimum_scale


CONDITIONS = Moirai2Normalization.conditions()


@dataclass(frozen=True)
class Moirai2Config:
    context_length: int
    predict_horizon: int
    patch_size: int
    d_model: int
    d_ff: int
    num_layers: int
    max_seq_len: int
    attn_dropout_p: float
    dropout_p: float
    scaling: bool
    quantile_levels: tuple[float, ...]
    grad_clip_norm: float

    zero_unobserved_input: bool = False

    @property
    def num_predict_token(self) -> int:
        return self.predict_horizon // self.patch_size

    @property
    def context_token_length(self) -> int:
        return self.context_length // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.context_token_length + self.num_predict_token


def build_moirai2_model(config: Moirai2Config, seed: int) -> Moirai2Module:
    if config.context_length % config.patch_size != 0:
        raise ValueError("context_length must be divisible by patch_size")
    if config.predict_horizon % config.patch_size != 0:
        raise ValueError("predict_horizon must be divisible by patch_size")
    if 0.5 not in config.quantile_levels:
        raise ValueError("quantile_levels must include the median (0.5)")
    if config.num_patches > config.max_seq_len:
        raise ValueError(
            f"num_patches ({config.num_patches}) exceeds max_seq_len "
            f"({config.max_seq_len})"
        )
    if not config.scaling:
        raise ValueError(
            "moirai2.scaling must be true; the loss-space conditions are "
            "indistinguishable without instance normalization"
        )

    generator_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        model = Moirai2Module(
            d_model=config.d_model,
            d_ff=config.d_ff,
            num_layers=config.num_layers,
            patch_size=config.patch_size,
            max_seq_len=config.max_seq_len,
            attn_dropout_p=config.attn_dropout_p,
            dropout_p=config.dropout_p,
            scaling=config.scaling,
            num_predict_token=config.num_predict_token,
            quantile_levels=config.quantile_levels,
        )

        Moirai2Normalization.from_model(model).disable(model)
        return model
    finally:
        torch.random.set_rng_state(generator_state)


@dataclass
class Moirai2Batch:
    target: torch.Tensor
    observed_mask: torch.Tensor
    sample_id: torch.Tensor
    time_id: torch.Tensor
    variate_id: torch.Tensor
    prediction_mask: torch.Tensor
    dataset: np.ndarray
    domain: np.ndarray
    frequency: np.ndarray
    scale: torch.Tensor

    def to(self, device: str) -> "Moirai2Batch":
        return Moirai2Batch(
            target=self.target.to(device),
            observed_mask=self.observed_mask.to(device),
            sample_id=self.sample_id.to(device),
            time_id=self.time_id.to(device),
            variate_id=self.variate_id.to(device),
            prediction_mask=self.prediction_mask.to(device),
            dataset=self.dataset,
            domain=self.domain,
            frequency=self.frequency,
            scale=self.scale.to(device),
        )


def make_batch(
    window_index: wi.WindowIndex,
    rows: pd.DataFrame,
    cache: wi.SeriesCache,
    config: Moirai2Config,
    *,
    scale_assignment: str | None = None,
    b_low: float = 1.0,
    b_high: float = 10.0,
) -> Moirai2Batch:
    seq_len = config.context_length + config.predict_horizon
    context_patches = config.context_token_length
    num_patches = config.num_patches
    n = len(rows)

    sequences = np.full((n, seq_len), np.nan, dtype=np.float32)
    scales = np.ones(n, dtype=np.float32)

    for i, (_, row) in enumerate(rows.iterrows()):
        window = window_index.window_values(row, cache)
        sequence = window[:seq_len].copy()
        valid = ~np.isnan(sequence)

        if scale_assignment is not None:
            b = window_index.scale_for(row, scale_assignment, b_low, b_high)
            mean = row["context_mean"]
            std = row["context_std"]
            sequence[valid] = b * (sequence[valid] - mean) / std
            scales[i] = b

        sequences[i] = sequence

    observed = ~np.isnan(sequences)
    sequences = np.nan_to_num(sequences, nan=0.0)

    target = torch.from_numpy(sequences).reshape(n, num_patches, config.patch_size)
    observed_mask = torch.from_numpy(observed).reshape(
        n, num_patches, config.patch_size
    )
    sample_id = torch.ones(n, num_patches, dtype=torch.long)
    time_id = torch.arange(num_patches, dtype=torch.long).unsqueeze(0).expand(n, -1)
    variate_id = torch.zeros(n, num_patches, dtype=torch.long)
    prediction_mask = torch.zeros(n, num_patches, dtype=torch.bool)
    prediction_mask[:, context_patches:] = True

    return Moirai2Batch(
        target=target,
        observed_mask=observed_mask,
        sample_id=sample_id,
        time_id=time_id.clone(),
        variate_id=variate_id,
        prediction_mask=prediction_mask,
        dataset=rows["dataset"].to_numpy(),
        domain=rows["domain"].to_numpy(),
        frequency=rows["frequency"].to_numpy(),
        scale=torch.from_numpy(scales),
    )


def run_model(
    model: Moirai2Module, batch: Moirai2Batch, config: Moirai2Config
) -> tuple[torch.Tensor, torch.Tensor, normalization.TransformStats]:

    batch_size = batch.target.shape[0]
    context_mask = batch.observed_mask * ~batch.prediction_mask.unsqueeze(-1)
    backbone = Moirai2Normalization.from_model(model)
    z_sequence, stats = backbone.transform_input(
        batch.target.reshape(batch_size, -1),
        context_mask.reshape(batch_size, -1).float(),
    )
    if config.zero_unobserved_input:
        z_sequence = z_sequence * batch.observed_mask.reshape(batch_size, -1)
    preds, scaled_target = model(
        z_sequence.view_as(batch.target),
        batch.observed_mask,
        batch.sample_id,
        batch.time_id,
        batch.variate_id,
        batch.prediction_mask,
        training_mode=True,
    )

    pred_position = config.context_token_length - 1
    raw_preds = preds[:, pred_position].view(
        batch_size, model.num_predict_token, model.num_quantiles, model.patch_size
    )
    normalized_preds = raw_preds.permute(0, 2, 1, 3).reshape(
        batch_size, model.num_quantiles, config.predict_horizon
    )
    normalized_target = scaled_target[:, config.context_token_length :].reshape(
        batch_size, config.predict_horizon
    )
    return normalized_preds, normalized_target, stats


@dataclass
class Moirai2ForwardResult:
    loss_per_example: torch.Tensor
    normalized_mse: torch.Tensor
    mase: torch.Tensor
    degenerate: torch.Tensor
    original_point_forecast: torch.Tensor


def forward(
    model: Moirai2Module,
    batch: Moirai2Batch,
    condition: str,
    config: Moirai2Config,
) -> Moirai2ForwardResult:
    module = Moirai2Normalization.from_model(model).module(condition)

    normalized_preds, _, stats = run_model(model, batch, config)
    batch_size = normalized_preds.shape[0]
    context_patches = config.context_token_length

    future_target = batch.target[:, context_patches:].reshape(
        batch_size, config.predict_horizon
    )
    future_valid = batch.observed_mask[:, context_patches:].reshape(
        batch_size, config.predict_horizon
    )

    predictions, target = module.transform_target_and_output(
        normalized_preds, future_target, stats
    )

    loss = quantile.pinball_loss(
        predictions.transpose(1, 2),
        target,
        model.quantile_levels,
        valid=future_valid,
        reduction="none",
    )

    median_index = model.quantile_levels.index(0.5)
    original_point = stats.inverse(normalized_preds[:, median_index])
    standardized_error = (original_point - future_target) / stats.scale.unsqueeze(-1)
    normalized_mse = pointwise.masked_mse(
        standardized_error,
        torch.zeros_like(standardized_error),
        future_valid,
        reduction="none",
    )
    original_mae = pointwise.masked_mae(
        original_point, future_target, future_valid, reduction="none"
    )
    periods = torch.as_tensor(
        [seasonality.seasonal_period(frequency) for frequency in batch.frequency],
        device=batch.target.device,
    )
    context_raw = batch.target[:, :context_patches].reshape(
        batch_size, config.context_length
    )
    context_valid = batch.observed_mask[:, :context_patches].reshape(
        batch_size, config.context_length
    )
    naive_mae = forecast.seasonal_naive_mae(context_raw, context_valid, periods)

    base_scale = stats.scale / batch.scale
    degenerate = base_scale <= stats.scheme.scale_floor * (1.0 + 1e-6)
    nan = torch.tensor(float("nan"), device=batch.target.device)
    return Moirai2ForwardResult(
        loss_per_example=loss,
        normalized_mse=torch.where(degenerate, nan, normalized_mse),
        mase=torch.where(degenerate, nan, original_mae / naive_mae),
        degenerate=degenerate,
        original_point_forecast=original_point,
    )


def training_step_metrics(
    model: Moirai2Module,
    batch: Moirai2Batch,
    condition: str,
    config: Moirai2Config,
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
        tracked_parameters=model.out_proj.parameters(),
    )
    optimizer.step()

    return {
        "loss": float(loss.detach()),
        "loss_per_example": result.loss_per_example.detach().cpu().numpy(),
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
class Moirai2Forecaster:
    model: Moirai2Module
    config: Moirai2Config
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
        seq_len = self.context_length + self.horizon
        sequence = np.zeros((batch_size, seq_len), dtype=np.float32)
        observed = np.zeros((batch_size, seq_len), dtype=bool)
        sequence[:, : self.context_length] = context
        observed[:, : self.context_length] = valid > 0

        num_patches = self.config.num_patches
        patch = self.config.patch_size
        context_patches = self.config.context_token_length
        prediction_mask = torch.zeros(batch_size, num_patches, dtype=torch.bool)
        prediction_mask[:, context_patches:] = True

        batch = Moirai2Batch(
            target=torch.from_numpy(sequence).reshape(batch_size, num_patches, patch),
            observed_mask=torch.from_numpy(observed).reshape(
                batch_size, num_patches, patch
            ),
            sample_id=torch.ones(batch_size, num_patches, dtype=torch.long),
            time_id=torch.arange(num_patches, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .clone(),
            variate_id=torch.zeros(batch_size, num_patches, dtype=torch.long),
            prediction_mask=prediction_mask,
            dataset=np.empty(batch_size, dtype=object),
            domain=np.empty(batch_size, dtype=object),
            frequency=np.asarray(freqs, dtype=object),
            scale=torch.ones(batch_size),
        ).to(self.device)

        with torch.no_grad():
            normalized, _, stats = run_model(self.model, batch, self.config)
            original = stats.inverse(normalized)

        return original.permute(0, 2, 1).float().cpu().numpy()


def build_forecaster(cfg, checkpoint_path, device: str) -> Moirai2Forecaster:
    model_config = Moirai2Config(**OmegaConf.to_container(cfg.moirai2, resolve=True))
    model = build_moirai2_model(model_config, seed=cfg.seed)
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return Moirai2Forecaster(
        model=model,
        config=model_config,
        device=device,
        context_length=model_config.context_length,
        horizon=model_config.predict_horizon,
        quantiles=list(model_config.quantile_levels),
    )


from omegaconf import OmegaConf

from src.data import seasonality
from src.losses import pointwise, quantile
from src.metrics import forecast
from src.training import gradients
