import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import datasets
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.data.gifteval import corpus as gc

WINDOW_INDEX_VERSION = "v1"


def stable_seed(*parts: object) -> int:

    joined = ":".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(joined).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def unit_interval(*parts: object) -> float:

    return stable_seed(*parts) / 2**63


class SeriesCache:
    def __init__(self, corpus_root: Path):
        self.corpus_root = Path(corpus_root)
        self._datasets: dict[str, datasets.Dataset] = {}
        self._id_to_row: dict[str, dict[str, int]] = {}

    def dataset(self, name: str) -> datasets.Dataset:
        if name not in self._datasets:
            ds = datasets.load_from_disk(str(self.corpus_root / name))
            self._datasets[name] = ds.with_format("numpy")
        return self._datasets[name]

    def row_index(self, name: str, series_id: str) -> int:
        if name not in self._id_to_row:
            ds = self.dataset(name)
            self._id_to_row[name] = {
                str(item_id): i for i, item_id in enumerate(ds["item_id"])
            }
        return self._id_to_row[name][series_id]

    def target(self, name: str, series_id: str) -> np.ndarray:
        row = self.row_index(name, series_id)
        return np.asarray(self.dataset(name)[row]["target"], dtype=np.float32)

    def window(self, name: str, series_id: str, start: int, stop: int) -> np.ndarray:
        return self.target(name, series_id)[start:stop]


class StandardizedSeriesCache(SeriesCache):
    def __init__(self, corpus_root: Path):
        super().__init__(corpus_root)
        self._stats: dict[tuple[str, str], tuple[float, float]] = {}

    def window(self, name: str, series_id: str, start: int, stop: int) -> np.ndarray:

        values = self.target(name, series_id)
        key = (name, series_id)
        if key not in self._stats:
            full = values.astype(np.float64)
            mean = float(np.nanmean(full))
            std = float(np.nanstd(full))
            self._stats[key] = (mean, std if std > 0 else 1.0)
        mean, std = self._stats[key]
        window = values[start:stop].astype(np.float64)
        return ((window - mean) / std).astype(np.float32)


@dataclass(frozen=True)
class WindowIndexConfig:
    context_length: int = 512
    prediction_length: int = 128
    stride: int = 512
    val_series_fraction: float = 0.1
    min_valid_fraction: float = 0.9
    base_seed: int = 0
    max_windows_per_series: int | None = None
    min_context_length: int | None = None
    min_prediction_length: int | None = None

    def __post_init__(self):
        if (self.min_context_length is None) != (self.min_prediction_length is None):
            raise ValueError(
                "min_context_length and min_prediction_length must be set "
                "together or not at all"
            )
        if self.min_context_length is None:
            return
        if self.min_context_length > self.context_length:
            raise ValueError("min_context_length exceeds context_length")
        if self.min_prediction_length > self.prediction_length:
            raise ValueError("min_prediction_length exceeds prediction_length")


def series_geometry(n: int, config: WindowIndexConfig) -> tuple[int, int] | None:

    max_context = config.context_length
    max_prediction = config.prediction_length
    if config.min_context_length is None:
        if n < max_context + max_prediction:
            return None
        return max_context, max_prediction

    ratio = max_context // max_prediction
    prediction = min(
        max(n // (ratio + 1), config.min_prediction_length), max_prediction
    )
    context = min(max_context, n - prediction)
    if context < config.min_context_length:
        context = config.min_context_length
        prediction = n - context
    if context < config.min_context_length:
        return None
    if prediction < config.min_prediction_length:
        return None
    return context, prediction


class WindowIndex:
    def __init__(
        self, table: pd.DataFrame, config: WindowIndexConfig, corpus_root: Path
    ):
        self.table = table
        self.config = config
        self.corpus_root = Path(corpus_root)
        datasets = sorted(
            table["dataset"].unique(),
            key=lambda dataset: stable_seed(config.base_seed, "dataset_scale", dataset),
        )
        split = len(datasets) // 2
        self._dataset_scale_group = {
            dataset: int(i >= split) for i, dataset in enumerate(datasets)
        }

    def __len__(self) -> int:
        return len(self.table)

    def split(self, name: str) -> pd.DataFrame:
        if name not in ("train", "val"):
            raise ValueError(f"unknown split {name!r}")
        return self.table[self.table["split"] == name]

    def dataset_scale_groups(self) -> dict[str, int]:

        return dict(self._dataset_scale_group)

    def window_values(self, row: pd.Series, cache: SeriesCache) -> np.ndarray:

        start = int(row["window_start"])
        context_length = int(row["context_length"])
        prediction_length = int(row["prediction_length"])
        max_context = self.config.context_length
        max_prediction = self.config.prediction_length
        window = cache.window(
            row["dataset"],
            row["series_id"],
            start,
            start + context_length + prediction_length,
        )
        if context_length == max_context and prediction_length == max_prediction:
            return window
        padded = np.full(max_context + max_prediction, np.nan, dtype=window.dtype)
        padded[max_context - context_length : max_context] = window[:context_length]
        padded[max_context : max_context + prediction_length] = window[context_length:]
        return padded

    def valid_mask(self, row: pd.Series, cache: SeriesCache) -> np.ndarray:
        return ~np.isnan(self.window_values(row, cache))

    def mask_generator(self, row: pd.Series) -> torch.Generator:
        return torch.Generator().manual_seed(int(row["mask_seed"]))

    def augmentation_generator(self, row: pd.Series) -> torch.Generator:
        return torch.Generator().manual_seed(int(row["aug_seed"]))

    def scale_for(
        self, row: pd.Series, assignment: str, b_low: float, b_high: float
    ) -> float:

        if assignment not in ("A", "B"):
            raise ValueError(f"unknown scale assignment {assignment!r}")
        low_group = 0 if assignment == "A" else 1
        group = self._dataset_scale_group[str(row["dataset"])]
        return b_low if group == low_group else b_high

    def save(self, path: Path, dataset_names: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(self.table, preserve_index=False)
        metadata = dict(table.schema.metadata)
        metadata[b"window_index"] = index_signature(
            self.config, self.corpus_root, dataset_names
        )
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
            pq.write_table(table.replace_schema_metadata(metadata), tmp)
            tmp.close()
            Path(tmp.name).replace(path)

    @classmethod
    def load(
        cls,
        path: Path,
        config: WindowIndexConfig,
        corpus_root: Path,
        dataset_names: list[str],
    ) -> "WindowIndex":
        parquet = pq.ParquetFile(path)
        metadata = parquet.schema_arrow.metadata
        expected = index_signature(config, corpus_root, dataset_names)
        if b"window_index" not in metadata or metadata[b"window_index"] != expected:
            raise ValueError(
                f"Index {path} does not match the corpus or window settings. "
                "Choose a fresh window_index.cache_path or rebuild the index."
            )
        return cls(parquet.read().to_pandas(), config, corpus_root)


def index_signature(
    config: WindowIndexConfig, corpus_root: Path, dataset_names: list[str]
) -> bytes:
    root = corpus_root.resolve()
    sources = {}
    for name in sorted(dataset_names):
        directory = root / name
        files = [directory / "state.json", directory / "dataset_info.json"]
        files.extend(sorted(directory.glob("data-*.arrow")))
        sources[name] = []
        for path in files:
            stat = path.stat()
            sources[name].append((path.name, stat.st_size, stat.st_mtime_ns))
    return json.dumps(
        [WINDOW_INDEX_VERSION, asdict(config), str(root), sources], sort_keys=True
    ).encode()


def build_batch_schedule(
    index: "WindowIndex",
    split: str,
    dataset_weights: dict[str, float],
    steps: int,
    batch_size: int,
    schedule_seed: int,
) -> np.ndarray:

    table = index.split(split).reset_index(drop=True)
    if table.empty:
        raise ValueError(
            f"no windows in split={split!r} to build a batch schedule from"
        )
    datasets_present = sorted(table["dataset"].unique())
    missing = set(datasets_present) - set(dataset_weights)
    if missing:
        raise ValueError(f"dataset_weights missing entries for {sorted(missing)}")
    weights = np.array([dataset_weights[d] for d in datasets_present], dtype=np.float64)
    weights = weights / weights.sum()

    series_layout: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for dataset, group in table.groupby("dataset", sort=False):
        row_positions = group.index.to_numpy()
        order = np.argsort(group["series_id"].to_numpy(), kind="stable")
        sorted_positions = row_positions[order]
        _, counts_per_series = np.unique(
            group["series_id"].to_numpy()[order], return_counts=True
        )
        offsets = np.concatenate(([0], np.cumsum(counts_per_series)))[:-1]
        series_layout[dataset] = (sorted_positions, offsets, counts_per_series)

    rng = np.random.default_rng(schedule_seed)
    n = steps * batch_size
    dataset_draws = rng.choice(len(datasets_present), size=n, p=weights)
    schedule = np.empty(n, dtype=np.int64)
    for d_idx, dataset in enumerate(datasets_present):
        draw_mask = dataset_draws == d_idx
        count = int(draw_mask.sum())
        if count == 0:
            continue
        sorted_positions, offsets, counts_per_series = series_layout[dataset]
        series_choice = rng.integers(0, len(counts_per_series), size=count)
        local_idx = rng.integers(0, counts_per_series[series_choice])
        global_idx = offsets[series_choice] + local_idx
        schedule[draw_mask] = sorted_positions[global_idx]
    return schedule.reshape(steps, batch_size)


def _series_split(
    base_seed: int, dataset: str, series_id: str, val_fraction: float
) -> str:
    return (
        "val"
        if unit_interval(base_seed, "split", dataset, series_id) < val_fraction
        else "train"
    )


def build_window_index(
    corpus_root: Path,
    dataset_names: list[str],
    domain_map: dict[str, dict],
    config: WindowIndexConfig,
) -> WindowIndex:

    corpus_root = Path(corpus_root)
    rows: list[dict] = []

    for name in dataset_names:
        info = gc.describe_dataset(
            corpus_root, name, domain_map, compute_checksum=False
        )
        if not info.is_univariate:
            continue
        ds = datasets.load_from_disk(str(corpus_root / name)).with_format("numpy")
        n_series = len(ds)

        for batch_start in range(0, n_series, gc.BATCH_SIZE):
            batch = ds[batch_start : batch_start + gc.BATCH_SIZE]
            item_ids, freqs, targets = batch["item_id"], batch["freq"], batch["target"]
            for i in range(len(item_ids)):
                series_id = str(item_ids[i])
                frequency = str(freqs[i])
                target = np.asarray(targets[i], dtype=np.float32)
                n = target.shape[0]
                geometry = series_geometry(n, config)
                if geometry is None:
                    continue
                context_length, prediction_length = geometry
                window_length = context_length + prediction_length

                split = _series_split(
                    config.base_seed, name, series_id, config.val_series_fraction
                )
                starts = list(range(0, n - window_length + 1, config.stride))
                if config.max_windows_per_series is not None:
                    starts = starts[: config.max_windows_per_series]

                for window_start in starts:
                    window = target[window_start : window_start + window_length]
                    valid_fraction = float((~np.isnan(window)).mean())
                    if valid_fraction < config.min_valid_fraction:
                        continue
                    context = window[:context_length]
                    valid_context = context[~np.isnan(context)]
                    if valid_context.size == 0:
                        continue
                    context_mean = float(valid_context.mean())
                    context_std = float(valid_context.std())
                    if context_std <= 0.0 or not np.isfinite(context_std):
                        continue

                    rows.append(
                        {
                            "dataset": name,
                            "domain": info.domain,
                            "frequency": frequency,
                            "series_id": series_id,
                            "window_start": window_start,
                            "context_length": context_length,
                            "prediction_length": prediction_length,
                            "valid_fraction": valid_fraction,
                            "context_mean": context_mean,
                            "context_std": context_std,
                            "mask_seed": stable_seed(
                                config.base_seed, "mask", name, series_id, window_start
                            ),
                            "aug_seed": stable_seed(
                                config.base_seed, "aug", name, series_id, window_start
                            ),
                            "split": split,
                        }
                    )

    if not rows:
        raise ValueError(
            "window index is empty; check context/prediction length against the "
            "requested datasets' series lengths"
        )
    table = pd.DataFrame.from_records(rows)
    return WindowIndex(table, config, corpus_root)


def geometry_distribution(table: pd.DataFrame) -> pd.DataFrame:

    counts = (
        table.groupby(["context_length", "prediction_length"])
        .size()
        .reset_index(name="n_windows")
        .sort_values("n_windows", ascending=False)
    )
    counts["share"] = counts["n_windows"] / counts["n_windows"].sum()
    return counts


def build_and_save_window_index(
    corpus_root: Path,
    output: Path,
    datasets_csv: str | None,
    config: WindowIndexConfig,
    exclude_csv: str | None = None,
) -> None:

    domain_map = gc.load_domain_map()
    exclude = exclude_csv.split(",") if exclude_csv is not None else []
    dataset_names = (
        [n for n in datasets_csv.split(",") if n not in set(exclude)]
        if datasets_csv is not None
        else gc.discover_dataset_dirs(corpus_root, exclude)
    )
    print(f"building window index over {len(dataset_names)} datasets ...")
    if exclude:
        print(f"holding out {len(exclude)} dataset(s) from training: {exclude}")
    if config.min_context_length is None:
        print(
            f"window_length = context_length + prediction_length = "
            f"{config.context_length + config.prediction_length} raw points; "
            "any series shorter than that contributes zero windows"
        )
    else:
        minimum = config.min_context_length + config.min_prediction_length
        print(
            f"variable geometry, up to {config.context_length}+"
            f"{config.prediction_length} and down to {config.min_context_length}+"
            f"{config.min_prediction_length}; any series shorter than {minimum} "
            "raw points contributes zero windows"
        )
    index = build_window_index(corpus_root, dataset_names, domain_map, config)
    index.save(output, dataset_names)

    n_train, n_val = len(index.split("train")), len(index.split("val"))
    print(f"n_windows={len(index)} n_train={n_train} n_val={n_val}")
    print("realized geometry:")
    print(geometry_distribution(index.table).to_string(index=False))

    covered = set(index.table["dataset"].unique())
    zero_window_datasets = sorted(set(dataset_names) - covered)
    if zero_window_datasets:
        print(
            f"WARNING: {len(zero_window_datasets)} requested dataset(s) contributed "
            f"zero windows (series too short for window_length, or all-multivariate): "
            f"{zero_window_datasets}"
        )
    print(f"saved to {output}")
