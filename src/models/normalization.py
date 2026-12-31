from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TransformStats:
    loc: torch.Tensor
    scale: torch.Tensor
    degenerate: torch.Tensor
    scheme: "NormalizationScheme"

    def _broadcast(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return self.loc.view(shape), self.scale.view(shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        loc, scale = self._broadcast(x)
        return self.scheme.forward(x, loc, scale)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        loc, scale = self._broadcast(z)
        return self.scheme.inverse(z, loc, scale)


class NormalizationScheme(ABC):
    scale_floor: float

    @abstractmethod
    def statistics(
        self, source: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pass

    def forward(
        self, x: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return (x - loc) / scale

    def inverse(
        self, z: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return z * scale + loc


class StandardScheme(NormalizationScheme):
    def __init__(self, eps: float = 1e-5, correction: int = 1):
        self.eps = eps
        self.correction = correction
        self.scale_floor = eps

    def statistics(
        self, source: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        count = valid.sum(dim=-1).clamp_min(1.0)
        loc = (source * valid).sum(dim=-1) / count
        centered = (source - loc.unsqueeze(-1)) * valid
        denominator = (count - self.correction).clamp_min(1.0)
        scale = (centered.square().sum(dim=-1) / denominator).sqrt() + self.eps
        return loc, scale


class PopulationStdScheme(NormalizationScheme):
    def __init__(self, eps: float = 1e-5):
        self.eps = eps
        self.scale_floor = eps

    def statistics(
        self, source: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        masked = torch.where(valid.bool(), source, torch.nan)
        loc = masked.nanmean(dim=-1)
        centered = masked - loc.unsqueeze(-1)
        scale = centered.square().nanmean(dim=-1).sqrt() + self.eps
        return loc, scale


class FlooredStdScheme(NormalizationScheme):
    def __init__(self, correction: int = 1, minimum_scale: float = 1e-5):
        self.correction = correction
        self.minimum_scale = minimum_scale
        self.scale_floor = minimum_scale**0.5

    def statistics(
        self, source: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = source.double()
        mask = valid.double()
        count = mask.sum(dim=-1)
        loc = torch.where(count > 0, (x * mask).sum(dim=-1) / count.clamp_min(1.0), 0.0)
        centered = (x - loc.unsqueeze(-1)).square() * mask
        denominator = count - self.correction
        variance = torch.where(
            denominator > 0, centered.sum(dim=-1) / denominator.clamp_min(1.0), 0.0
        )
        scale = (variance + self.minimum_scale).sqrt()
        return loc.float(), scale.float()


class AbsMeanScheme(NormalizationScheme):
    def __init__(self):
        self.scale_floor = 0.0

    def statistics(
        self, source: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = source.double()
        mask = valid.double()
        count = mask.sum(dim=-1)
        scale = torch.where(
            count > 0, (x.abs() * mask).sum(dim=-1) / count.clamp_min(1.0), 0.0
        )
        return torch.zeros_like(scale).float(), scale.float()


class ArcsinhStdScheme(NormalizationScheme):
    def __init__(self, eps: float = 1e-5, use_arcsinh: bool = True):
        self.eps = eps
        self.use_arcsinh = use_arcsinh
        self.scale_floor = eps

    def statistics(
        self, source: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.where(valid.bool(), source, torch.nan).to(torch.float32)
        loc = torch.nan_to_num(x.nanmean(dim=-1), nan=0.0)
        scale = torch.nan_to_num(
            (x - loc.unsqueeze(-1)).square().nanmean(dim=-1).sqrt(), nan=1.0
        )
        scale = torch.where(scale == 0, torch.tensor(self.eps, device=x.device), scale)
        return loc, scale

    def forward(
        self, x: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        original_dtype = x.dtype
        scaled = (x.to(torch.float32) - loc) / scale
        if self.use_arcsinh:
            scaled = torch.arcsinh(scaled)
        return scaled.to(original_dtype)

    def inverse(
        self, z: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        original_dtype = z.dtype
        z = z.to(torch.float32)
        if self.use_arcsinh:
            z = torch.sinh(z)
        return (z * scale + loc).to(original_dtype)


class NormalizationModule(nn.Module, ABC):
    def __init__(self, scheme: NormalizationScheme, apply_causal_norm: bool = False):
        super().__init__()
        self.scheme = scheme
        self.apply_causal_norm = apply_causal_norm

    def transform_input(
        self,
        context: torch.Tensor,
        valid: torch.Tensor | None = None,
        extra_context: torch.Tensor | None = None,
        extra_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, TransformStats]:

        if self.apply_causal_norm and extra_context is None:
            raise ValueError(
                "apply_causal_norm is set but extra_context is None, so there "
                "is no prior window to take statistics from"
            )

        if valid is None:
            valid = torch.ones_like(context)
        if self.apply_causal_norm:
            source = extra_context
            source_valid = (
                extra_valid if extra_valid is not None else torch.ones_like(source)
            )
        else:
            source, source_valid = context, valid

        loc, scale = self.scheme.statistics(source, source_valid)
        stats = TransformStats(
            loc=loc,
            scale=scale,
            degenerate=scale <= self.scheme.scale_floor * (1.0 + 1e-6),
            scheme=self.scheme,
        )
        return stats.forward(context), stats

    @abstractmethod
    def transform_target_and_output(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        stats: TransformStats,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pass

    def align_target_output(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        stats: TransformStats,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.transform_target_and_output(output, target, stats)


class SIT(NormalizationModule):
    def transform_target_and_output(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        stats: TransformStats,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return output, stats.forward(target)


class RevIN(NormalizationModule):
    def transform_target_and_output(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        stats: TransformStats,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return stats.inverse(output), target


class BackboneNormalization(ABC):
    normalized_condition: str
    original_condition: str

    def __init__(self, scheme: NormalizationScheme, apply_causal_norm: bool = False):
        self.scheme = scheme
        self.apply_causal_norm = apply_causal_norm

        self._input = SIT(scheme, apply_causal_norm)

    def transform_input(
        self,
        context: torch.Tensor,
        valid: torch.Tensor | None = None,
        extra_context: torch.Tensor | None = None,
        extra_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, TransformStats]:

        return self._input.transform_input(context, valid, extra_context, extra_valid)

    @classmethod
    def conditions(cls) -> tuple[str, str]:

        return (cls.normalized_condition, cls.original_condition)

    @abstractmethod
    def disable(self, model) -> None:
        pass

    def module(
        self, condition: str, apply_causal_norm: bool = False
    ) -> NormalizationModule:

        if condition == self.normalized_condition:
            return SIT(self.scheme, self.apply_causal_norm or apply_causal_norm)
        if condition == self.original_condition:
            return RevIN(self.scheme, self.apply_causal_norm or apply_causal_norm)
        raise ValueError(
            f"unknown condition {condition!r}, must be one of {self.conditions()}"
        )
