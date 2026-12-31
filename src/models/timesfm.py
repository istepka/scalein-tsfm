from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch

from src.data.gifteval import window_index as wi
from src.models import normalization
from src.models.vendor.timesfm_2p5 import util as tf_util
from src.models.vendor.timesfm_2p5.timesfm_2p5_base import TimesFM_2p5_200M_Definition
from src.models.vendor.timesfm_2p5.timesfm_2p5_torch import (
    TimesFM_2p5_200M_torch_module,
)

TIMESFM_REVISION = "3dae50b20d7a724981e8ea36cda75578f80dd2dc"
OBJECTIVES = ("mse", "combined")


class TimesFM25Scheme(normalization.NormalizationScheme):
    def __init__(self, patch_len: int = 32, tolerance: float = 1e-6):
        self.patch_len = patch_len
        self.scale_floor = tolerance

    def patch_statistics(
        self, source: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:

        batch_size = source.shape[0]
        patched = source.view(batch_size, -1, self.patch_len)
        masks = valid.view(batch_size, -1, self.patch_len) < 0.5

        zeros = torch.zeros(batch_size, dtype=source.dtype, device=source.device)
        n, mu, sigma = zeros, zeros, zeros
        patch_mu, patch_sigma = [], []
        for i in range(patched.shape[1]):
            (n, mu, sigma), _ = tf_util.update_running_stats(
                n, mu, sigma, patched[:, i], masks[:, i]
            )
            patch_mu.append(mu)
            patch_sigma.append(sigma)
        return torch.stack(patch_mu, dim=1), torch.stack(patch_sigma, dim=1)

    def statistics(
        self, source: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mu, sigma = self.patch_statistics(source, valid)
        return mu[:, -1], sigma[:, -1].clamp_min(self.scale_floor)


class TimesFMNormalization(normalization.BackboneNormalization):
    normalized_condition = "timesfm_normalized"
    original_condition = "timesfm_native_original"

    def __init__(self, config: TimesFM_2p5_200M_Definition):
        super().__init__(TimesFM25Scheme(patch_len=config.input_patch_len))

    def disable(self, model: "ReducedTimesFM25") -> None:
        return None


CONDITIONS = TimesFMNormalization.conditions()


def _reduced(
    dims: int, heads: int, layers: int, output_patch_len: int = 128
) -> TimesFM_2p5_200M_Definition:

    full = TimesFM_2p5_200M_Definition()
    return replace(
        full,
        output_patch_len=output_patch_len,
        tokenizer=replace(full.tokenizer, hidden_dims=dims, output_dims=dims),
        stacked_transformers=replace(
            full.stacked_transformers,
            num_layers=layers,
            transformer=replace(
                full.stacked_transformers.transformer,
                model_dims=dims,
                hidden_dims=dims,
                num_heads=heads,
            ),
        ),
        output_projection_point=replace(
            full.output_projection_point,
            input_dims=dims,
            hidden_dims=dims,
            output_dims=output_patch_len * (len(full.quantiles) + 1),
        ),
    )


CONFIG_17M = _reduced(dims=512, heads=8, layers=10)


CONFIG_50M = _reduced(dims=800, heads=10, layers=12)


class ReducedTimesFM25(TimesFM_2p5_200M_torch_module):
    def __init__(self, config: TimesFM_2p5_200M_Definition):
        self.config = config
        super().__init__()
        self.output_projection_quantiles = None

    def forward(self, inputs, masks, decode_caches=None):
        tokenizer_inputs = torch.cat([inputs, masks.to(inputs.dtype)], dim=-1)
        output_embeddings = self.tokenizer(tokenizer_inputs)
        if decode_caches is None:
            decode_caches = [None] * self.x
        new_decode_caches = []
        for i, layer in enumerate(self.stacked_xf):
            output_embeddings, new_cache = layer(
                output_embeddings, masks[..., -1], decode_caches[i]
            )
            new_decode_caches.append(new_cache)
        return self.output_projection_point(output_embeddings), new_decode_caches


def build_timesfm_model(
    config: TimesFM_2p5_200M_Definition, seed: int
) -> ReducedTimesFM25:

    generator_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        return ReducedTimesFM25(config)
    finally:
        torch.random.set_rng_state(generator_state)


@dataclass
class TimesFMBatch:
    context: torch.Tensor
    context_padding: torch.Tensor
    target: torch.Tensor
    target_valid: torch.Tensor
    dataset: np.ndarray
    domain: np.ndarray
    frequency: np.ndarray
    scale: torch.Tensor

    def to(self, device: str) -> "TimesFMBatch":
        return TimesFMBatch(
            context=self.context.to(device),
            context_padding=self.context_padding.to(device),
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
    horizon_len: int,
    *,
    scale_assignment: str | None = None,
    b_low: float = 1.0,
    b_high: float = 10.0,
) -> TimesFMBatch:
    if window_index.config.prediction_length != horizon_len:
        raise ValueError(
            "window index prediction_length must equal the model's horizon_len "
            f"({window_index.config.prediction_length} != {horizon_len})"
        )
    context_length = window_index.config.context_length
    contexts = np.zeros((len(rows), context_length), dtype=np.float32)
    context_pad = np.zeros((len(rows), context_length), dtype=np.float32)
    targets = np.zeros((len(rows), horizon_len), dtype=np.float32)
    target_valid = np.zeros((len(rows), horizon_len), dtype=np.float32)
    scales = np.ones(len(rows), dtype=np.float32)

    for i, (_, row) in enumerate(rows.iterrows()):
        window = window_index.window_values(row, cache)
        context = window[:context_length]
        target = window[context_length : context_length + horizon_len]
        context_valid = ~np.isnan(context)
        tgt_valid = ~np.isnan(target)
        context = np.nan_to_num(context, nan=0.0)
        target = np.nan_to_num(target, nan=0.0)

        if scale_assignment is not None:
            b = window_index.scale_for(row, scale_assignment, b_low, b_high)
            mean = row["context_mean"]
            std = row["context_std"]
            context[context_valid] = b * (context[context_valid] - mean) / std
            context[~context_valid] = 0.0
            target[tgt_valid] = b * (target[tgt_valid] - mean) / std
            target[~tgt_valid] = 0.0
            scales[i] = b

        contexts[i] = context
        context_pad[i] = 1.0 - context_valid
        targets[i] = target
        target_valid[i] = tgt_valid

    return TimesFMBatch(
        context=torch.from_numpy(contexts),
        context_padding=torch.from_numpy(context_pad),
        target=torch.from_numpy(targets),
        target_valid=torch.from_numpy(target_valid),
        dataset=rows["dataset"].to_numpy(),
        domain=rows["domain"].to_numpy(),
        frequency=rows["frequency"].to_numpy(),
        scale=torch.from_numpy(scales),
    )


def run_decoder(model: ReducedTimesFM25, batch: TimesFMBatch):

    valid = 1.0 - batch.context_padding
    backbone = TimesFMNormalization(model.config)
    _, stats = backbone.transform_input(batch.context, valid)

    batch_size = batch.context.shape[0]
    patched = batch.context.view(batch_size, -1, model.p)
    patched_masks = valid.view(batch_size, -1, model.p) < 0.5
    patch_mu, patch_sigma = stats.scheme.patch_statistics(batch.context, valid)

    normed_inputs = tf_util.revin(patched, patch_mu, patch_sigma, reverse=False)
    normed_inputs = torch.where(patched_masks, 0.0, normed_inputs)
    output_ts, _ = model(normed_inputs, patched_masks)

    _, num_patches, _ = output_ts.shape
    normalized_out = output_ts.view(batch_size, num_patches, model.o, model.q)

    last = normalized_out[:, -1]
    return last, stats.inverse(last), stats


@dataclass
class TimesFMForwardResult:
    mse_per_example: torch.Tensor
    pinball_per_example: torch.Tensor
    loss_per_example: torch.Tensor
    normalized_mse: torch.Tensor
    mase: torch.Tensor
    degenerate: torch.Tensor
    original_point_forecast: torch.Tensor


def forward(
    model: ReducedTimesFM25,
    batch: TimesFMBatch,
    condition: str,
) -> TimesFMForwardResult:
    module = TimesFMNormalization(model.config).module(condition)

    normalized_out, original_out, stats = run_decoder(model, batch)
    quantiles = model.config.quantiles

    base_sigma = stats.scale / batch.scale
    degenerate = base_sigma <= stats.scheme.scale_floor * (1.0 + 1e-6)

    predictions, target = module.transform_target_and_output(
        normalized_out, batch.target, stats
    )
    point = predictions[..., 0]
    quantile_pred = predictions[..., 1:]

    mse = pointwise.masked_mse(point, target, batch.target_valid, reduction="none")
    pinball = quantile.pinball_loss(
        quantile_pred,
        target,
        quantiles,
        valid=batch.target_valid,
        reduction="none",
    )

    normalized_target = stats.forward(batch.target)
    normalized_mse = pointwise.masked_mse(
        normalized_out[..., 0], normalized_target, batch.target_valid, reduction="none"
    )
    original_mae = pointwise.masked_mae(
        original_out[..., 0], batch.target, batch.target_valid, reduction="none"
    )
    periods = torch.as_tensor(
        [seasonality.seasonal_period(f) for f in batch.frequency],
        device=batch.target.device,
    )

    naive_mae = forecast.seasonal_naive_mae(
        batch.context, 1.0 - batch.context_padding, periods
    )

    nan = torch.tensor(float("nan"), device=normalized_mse.device)
    return TimesFMForwardResult(
        mse_per_example=mse,
        pinball_per_example=pinball,
        loss_per_example=mse + pinball,
        normalized_mse=torch.where(degenerate, nan, normalized_mse),
        mase=torch.where(degenerate, nan, original_mae / naive_mae),
        degenerate=degenerate,
        original_point_forecast=original_out[..., 0],
    )


def training_step_metrics(
    model: ReducedTimesFM25,
    batch: TimesFMBatch,
    condition: str,
    objective: str,
    optimizer: torch.optim.Optimizer,
    grad_clip_norm: float,
) -> dict:
    optimizer.zero_grad(set_to_none=True)
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    result = forward(model, batch, condition)

    keep = ~result.degenerate
    if not bool(keep.any()):
        raise RuntimeError("every window in the batch has a degenerate sigma")
    objective_loss = (
        result.mse_per_example if objective == "mse" else result.loss_per_example
    )
    loss = objective_loss[keep].mean()
    output_head_params = list(model.output_projection_point.parameters())
    gradient_metrics = gradients.backward_with_safe_gradient_clipping(
        loss,
        model.parameters(),
        grad_clip_norm,
        tracked_parameters=output_head_params,
    )
    optimizer.step()

    return {
        "loss": float(loss.detach()),
        "mse_per_example": result.mse_per_example.detach().cpu().numpy(),
        "pinball_per_example": result.pinball_per_example.detach().cpu().numpy(),
        "mse_to_pinball_loss_ratio": float(
            result.mse_per_example.detach().mean()
            / result.pinball_per_example.detach().mean().clamp_min(1e-12)
        ),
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
class TimesFMForecaster:
    model: ReducedTimesFM25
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

        batch = TimesFMBatch(
            context=torch.from_numpy(context.astype(np.float32)),
            context_padding=torch.from_numpy((1.0 - valid).astype(np.float32)),
            target=torch.zeros(batch_size, self.horizon),
            target_valid=torch.zeros(batch_size, self.horizon),
            dataset=np.empty(batch_size, dtype=object),
            domain=np.empty(batch_size, dtype=object),
            frequency=np.asarray(freqs, dtype=object),
            scale=torch.ones(batch_size),
        ).to(self.device)

        with torch.no_grad():
            _, original_out, _ = run_decoder(self.model, batch)

        return original_out[..., :1].float().cpu().numpy()


def build_forecaster(cfg, checkpoint_path, device: str) -> TimesFMForecaster:

    from src.training.tsfm import TIMESFM_CONFIGS

    model_config = TIMESFM_CONFIGS[cfg.timesfm.config_size]
    model = build_timesfm_model(model_config, seed=cfg.seed)
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state["model"])
    model.to(device).eval()

    context_length = int(cfg.window_index.context_length)
    if context_length % model_config.input_patch_len != 0:
        raise ValueError(
            f"context_length {context_length} is not a multiple of "
            f"input_patch_len {model_config.input_patch_len}, which the "
            "patching in run_decoder requires"
        )
    if cfg.timesfm.objective != "mse":
        raise ValueError(
            "build_forecaster scores the point head alone, which is correct "
            f"only for objective 'mse'; this run used {cfg.timesfm.objective!r}, "
            "which trains the quantile channels too"
        )
    return TimesFMForecaster(
        model=model,
        device=device,
        context_length=context_length,
        horizon=model_config.output_patch_len,
        quantiles=[0.5],
    )


from src.data import seasonality
from src.losses import pointwise, quantile
from src.metrics import forecast
from src.training import gradients
