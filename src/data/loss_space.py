from dataclasses import dataclass

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from src.data.windows import (
    VAL_SEED,
    context_normalize_windows,
    load_real_window_splits,
)


@dataclass
class Batch:
    context: torch.Tensor
    target: torch.Tensor
    category: torch.Tensor


class SyntheticTSDataset:
    def __init__(self, cfg: DictConfig, generator: torch.Generator):
        self.context_length = cfg.data.context_length
        self.horizon = cfg.data.horizon
        self.window_length = self.context_length + self.horizon
        self.category_names = [c.name for c in cfg.data.categories]
        self.num_categories = len(cfg.data.categories)

        self.windows = self._build_windows(cfg, train=True)
        self.batch_schedule = build_stratified_schedule(
            self.windows,
            self.context_length,
            cfg.train.batch_size,
            cfg.train.steps,
            generator,
        )
        self._build_val_set(cfg)

    def _build_windows(self, cfg: DictConfig, *, train: bool) -> list[torch.Tensor]:

        mean = cfg.data.mean
        cycle_length = cfg.data.cycle_length
        series_length = cfg.data.series_length
        spacing = 2.0 * np.pi / cfg.data.series_per_category
        equal_variance = cfg.data.equal_variance
        n_series = (
            cfg.data.series_per_category if train else cfg.data.val_series_per_category
        )
        offset = 0.0 if train else 0.5 * spacing

        t = np.arange(series_length, dtype=np.float64)
        windows_per_category = []
        for category in cfg.data.categories:
            scale = 1.0 if equal_variance else category.scale
            omega = 2.0 * np.pi * category.freq / cycle_length
            series_windows = []
            for s in range(n_series):
                phase = category.phase + offset + s * spacing
                signal = mean + scale * np.sin(omega * t + phase)
                series_windows.append(self._sliding_windows(signal))
            windows = np.concatenate(series_windows, axis=0)
            windows_per_category.append(torch.from_numpy(windows).float())
        return windows_per_category

    def _build_val_set(self, cfg: DictConfig):

        val_windows = self._build_windows(cfg, train=False)
        n = cfg.data.val_windows_per_category
        gen = torch.Generator().manual_seed(VAL_SEED)
        contexts, targets, categories = [], [], []
        for c, windows in enumerate(val_windows):
            pick = torch.randint(len(windows), (n,), generator=gen)
            chosen = windows[pick]
            contexts.append(chosen[:, : self.context_length])
            targets.append(chosen[:, self.context_length :])
            categories.append(torch.full((n,), c, dtype=torch.long))
        self.val_context = torch.cat(contexts, dim=0)
        self.val_target = torch.cat(targets, dim=0)
        self.val_category = torch.cat(categories, dim=0)

    def _sliding_windows(self, signal: np.ndarray) -> np.ndarray:
        n = len(signal) - self.window_length + 1
        idx = np.arange(self.window_length)[None, :] + np.arange(n)[:, None]
        return signal[idx]


class RegimeSwitchingDataset(SyntheticTSDataset):
    def _build_windows(self, cfg: DictConfig, *, train: bool) -> list[torch.Tensor]:
        regime_length = cfg.data.regime_length
        if regime_length < self.window_length:
            raise ValueError("regime_length must cover at least one window")
        windows_per_category = [[] for _ in cfg.data.categories]
        for _, signal, block_category in self.build_series(cfg, train=train):
            for block, c in enumerate(block_category):
                span = signal[block * regime_length : (block + 1) * regime_length]
                windows_per_category[int(c)].append(self._sliding_windows(span))
        return [
            torch.from_numpy(np.concatenate(windows, axis=0)).float()
            for windows in windows_per_category
        ]

    @staticmethod
    def build_series(
        cfg: DictConfig, *, train: bool
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:

        categories = cfg.data.categories
        n_categories = len(categories)
        regime_length = cfg.data.regime_length
        series_length = cfg.data.series_length
        if series_length % (regime_length * n_categories) != 0:
            raise ValueError(
                "series_length must be a multiple of regime_length * num_categories"
            )
        spacing = 2.0 * np.pi / cfg.data.series_per_category
        n_series = (
            cfg.data.series_per_category if train else cfg.data.val_series_per_category
        )
        offset = 0.0 if train else 0.5 * spacing
        low, high = cfg.data.series_scale_range
        rng = np.random.default_rng(0 if train else VAL_SEED)
        series_scales = np.exp(rng.uniform(np.log(low), np.log(high), n_series))

        t = np.arange(series_length, dtype=np.float64)
        n_blocks = series_length // regime_length
        series = []
        for s in range(n_series):
            block_category = (np.arange(n_blocks) + s) % n_categories
            signal = np.empty(series_length)
            for block, c in enumerate(block_category):
                category = categories[int(c)]
                scale = 1.0 if cfg.data.equal_variance else category.scale
                omega = 2.0 * np.pi * category.freq / cfg.data.cycle_length
                span = slice(block * regime_length, (block + 1) * regime_length)
                phase = category.phase + offset + s * spacing
                signal[span] = cfg.data.mean + scale * np.sin(omega * t[span] + phase)
            raw = series_scales[s] * signal
            standardized = (raw - raw.mean()) / raw.std()
            series.append((raw, standardized, block_category))
        return series


class RealShapeScaledDataset:
    def __init__(self, cfg: DictConfig, generator: torch.Generator):
        self.context_length = cfg.data.context_length
        self.horizon = cfg.data.horizon
        self.window_length = self.context_length + self.horizon
        self.category_names = [c.name for c in cfg.data.categories]
        self.num_categories = len(cfg.data.categories)

        train_windows, val_windows = load_real_window_splits(
            cfg, self.window_length, self.context_length
        )
        train_base = torch.from_numpy(
            context_normalize_windows(train_windows, self.context_length, mean=0.0)
        ).float()
        val_base = torch.from_numpy(
            context_normalize_windows(val_windows, self.context_length, mean=0.0)
        ).float()
        self.windows = self._scaled_category_windows(train_base, cfg)
        val_windows = self._scaled_category_windows(val_base, cfg)
        self.batch_schedule = build_stratified_schedule(
            self.windows,
            self.context_length,
            cfg.train.batch_size,
            cfg.train.steps,
            generator,
        )
        self._build_val_set(val_windows, cfg)

    def _scaled_category_windows(
        self, base_windows: torch.Tensor, cfg: DictConfig
    ) -> list[torch.Tensor]:
        out = []
        for category in cfg.data.categories:
            scale = 1.0 if cfg.data.equal_variance else category.scale
            out.append(cfg.data.mean + scale * base_windows)
        return out

    def _build_val_set(self, val_windows: list[torch.Tensor], cfg: DictConfig):
        n = cfg.data.val_windows_per_category
        gen = torch.Generator().manual_seed(VAL_SEED)
        contexts, targets, categories = [], [], []
        for c, windows in enumerate(val_windows):
            pick = torch.randint(len(windows), (n,), generator=gen)
            chosen = windows[pick]
            contexts.append(chosen[:, : self.context_length])
            targets.append(chosen[:, self.context_length :])
            categories.append(torch.full((n,), c, dtype=torch.long))
        self.val_context = torch.cat(contexts, dim=0)
        self.val_target = torch.cat(targets, dim=0)
        self.val_category = torch.cat(categories, dim=0)


class RealVarianceBinnedDataset:
    def __init__(self, cfg: DictConfig, generator: torch.Generator):
        self.context_length = cfg.data.context_length
        self.horizon = cfg.data.horizon
        self.window_length = self.context_length + self.horizon
        self.num_categories = len(cfg.data.categories)
        self.category_names = self._category_names()

        train_windows, val_windows = load_real_window_splits(
            cfg, self.window_length, self.context_length
        )
        thresholds = self._bin_thresholds(train_windows)
        self.windows = self._windows_by_bin(train_windows, thresholds, cfg)
        val_by_bin = self._windows_by_bin(val_windows, thresholds, cfg)
        self.batch_schedule = build_stratified_schedule(
            self.windows,
            self.context_length,
            cfg.train.batch_size,
            cfg.train.steps,
            generator,
        )
        self._build_val_set(val_by_bin, cfg)

    def _category_names(self) -> list[str]:
        if self.num_categories == 3:
            return ["low_var", "mid_var", "high_var"]
        return [f"var_bin_{i}" for i in range(self.num_categories)]

    def _bin_thresholds(self, windows: np.ndarray) -> np.ndarray:
        std = windows[:, : self.context_length].std(axis=1)
        quantiles = np.linspace(0.0, 1.0, self.num_categories + 1)
        return np.quantile(std, quantiles[1:-1])

    def _windows_by_bin(
        self, windows: np.ndarray, thresholds: np.ndarray, cfg: DictConfig
    ) -> list[torch.Tensor]:
        std = windows[:, : self.context_length].std(axis=1)
        assignment = np.searchsorted(thresholds, std, side="right")
        out = []
        for c in range(self.num_categories):
            bin_windows = windows[assignment == c]
            if len(bin_windows) == 0:
                raise ValueError(f"variance bin {c} is empty")
            if cfg.data.equal_variance:
                bin_windows = context_normalize_windows(
                    bin_windows, self.context_length, mean=cfg.data.mean
                )
            out.append(torch.from_numpy(bin_windows).float())
        return out

    def _build_val_set(self, val_windows: list[torch.Tensor], cfg: DictConfig):
        n = cfg.data.val_windows_per_category
        gen = torch.Generator().manual_seed(VAL_SEED)
        contexts, targets, categories = [], [], []
        for c, windows in enumerate(val_windows):
            pick = torch.randint(len(windows), (n,), generator=gen)
            chosen = windows[pick]
            contexts.append(chosen[:, : self.context_length])
            targets.append(chosen[:, self.context_length :])
            categories.append(torch.full((n,), c, dtype=torch.long))
        self.val_context = torch.cat(contexts, dim=0)
        self.val_target = torch.cat(targets, dim=0)
        self.val_category = torch.cat(categories, dim=0)


class RealScaleSwapDataset(RealShapeScaledDataset):
    def __init__(self, cfg: DictConfig, generator: torch.Generator):
        self.context_length = cfg.data.context_length
        self.horizon = cfg.data.horizon
        self.window_length = self.context_length + self.horizon
        self.category_names = [source.name for source in cfg.data.real_sources]
        self.num_categories = len(self.category_names)
        scales = list(cfg.data.scale_assignment)
        if len(scales) != self.num_categories:
            raise ValueError("scale_assignment must contain one scale per real source")

        train_by_source = []
        val_by_source = []
        for source, scale in zip(cfg.data.real_sources, scales):
            source_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
            source_cfg.data.real_shape_path = source.path
            source_cfg.data.real_shape_key = source.key
            source_cfg.data.real_value_scale = 1.0
            train_windows, val_windows = load_real_window_splits(
                source_cfg, self.window_length, self.context_length
            )
            train_windows = context_normalize_windows(
                train_windows, self.context_length, mean=0.0
            )
            val_windows = context_normalize_windows(
                val_windows, self.context_length, mean=0.0
            )
            train_by_source.append(torch.from_numpy(scale * train_windows).float())
            val_by_source.append(torch.from_numpy(scale * val_windows).float())

        self.windows = train_by_source
        self.batch_schedule = build_stratified_schedule(
            self.windows,
            self.context_length,
            cfg.train.batch_size,
            cfg.train.steps,
            generator,
        )
        self._build_val_set(val_by_source, cfg)


def build_stratified_schedule(
    windows_per_category: list[torch.Tensor],
    context_length: int,
    batch_size: int,
    steps: int,
    generator: torch.Generator,
) -> list[Batch]:
    num_categories = len(windows_per_category)
    if batch_size % num_categories != 0:
        raise ValueError(
            f"batch_size {batch_size} must be divisible by "
            f"num_categories {num_categories}"
        )
    per_category = batch_size // num_categories

    schedule = []
    for _ in range(steps):
        contexts, targets, categories = [], [], []
        for c, windows in enumerate(windows_per_category):
            pick = torch.randint(len(windows), (per_category,), generator=generator)
            chosen = windows[pick]
            contexts.append(chosen[:, :context_length])
            targets.append(chosen[:, context_length:])
            categories.append(torch.full((per_category,), c, dtype=torch.long))
        schedule.append(
            Batch(
                context=torch.cat(contexts, dim=0),
                target=torch.cat(targets, dim=0),
                category=torch.cat(categories, dim=0),
            )
        )
    return schedule
