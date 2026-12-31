from dataclasses import dataclass
from pathlib import Path

import datasets
import numpy as np
import pandas as pd

from src.eval import suites as eval_suites

FAVORITA_DATASET = "favorita_sales"


PREFIX = "trainsplit_"


@dataclass(frozen=True)
class TrainRegion:
    dataset: str
    item_id: str
    freq: str
    values: np.ndarray
    canonical_length: int
    official_horizon: int
    validation_size: int

    evaluated: bool


def train_end_index(
    canonical_length: int, official_horizon: int, validation_size: int
) -> int:

    return canonical_length - (2 * official_horizon - 1) - validation_size


def monash_and_m4_regions(monash_root: Path, m4_root: Path) -> list[TrainRegion]:

    items = []
    for suite in ("m1", "m3", "tourism"):
        items.extend(eval_suites.load_monash(monash_root, suite))
    items.extend(eval_suites.load_m4(m4_root))

    validation_size = {}
    for item in items:
        horizon = len(item.actual)
        validation_size[item.freq] = max(validation_size.get(item.freq, 0), horizon)

    out = []
    for item in items:
        values = np.concatenate((item.history, item.actual))
        horizon = len(item.actual)
        end = train_end_index(len(values), horizon, validation_size[item.freq])
        if end <= 0:
            continue
        out.append(
            TrainRegion(
                dataset=f"{PREFIX}{_dataset_name(item)}",
                item_id=item.item_id,
                freq=item.freq,
                values=values[:end].astype(np.float32),
                canonical_length=len(values),
                official_horizon=horizon,
                validation_size=validation_size[item.freq],
                evaluated=True,
            )
        )
    return out


def favorita_regions(corpus_root: Path) -> list[TrainRegion]:

    dataset = datasets.load_from_disk(str(Path(corpus_root) / FAVORITA_DATASET))
    horizon = eval_suites.FAVORITA_HORIZON
    out = []
    n_eligible = 0
    for batch in dataset.iter(batch_size=5000):
        for item_id, start, target in zip(
            batch["item_id"], batch["start"], batch["target"]
        ):
            values = np.asarray(target, dtype=np.float32)
            end_date = pd.Timestamp(start) + pd.Timedelta(days=len(values) - 1)
            evaluated = end_date == eval_suites.FAVORITA_END
            if evaluated:
                n_eligible += 1
                end = train_end_index(len(values), horizon, horizon)
            else:
                end = len(values)
            if end <= 0:
                continue
            out.append(
                TrainRegion(
                    dataset=f"{PREFIX}{FAVORITA_DATASET}",
                    item_id=str(item_id),
                    freq="D",
                    values=values[:end],
                    canonical_length=len(values),
                    official_horizon=horizon,
                    validation_size=horizon,
                    evaluated=evaluated,
                )
            )
    expected = eval_suites.EXPECTED_SERIES["favorita"]
    if n_eligible != expected:
        raise ValueError(
            f"Favorita: {n_eligible} series reach {eval_suites.FAVORITA_END}, "
            f"expected {expected}; the corpus copy has drifted from the one "
            "the eval harness scores"
        )
    return out


def _dataset_name(item: eval_suites.EvalSeries) -> str:

    if item.suite == "m4":
        return f"m4_{item.subset.lower()}"
    return item.subset


def write_regions(regions: list[TrainRegion], out_root: Path) -> dict[str, int]:

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    by_dataset: dict[str, list[TrainRegion]] = {}
    for region in regions:
        by_dataset.setdefault(region.dataset, []).append(region)

    counts = {}
    features = datasets.Features(
        {
            "item_id": datasets.Value("string"),
            "freq": datasets.Value("string"),
            "target": datasets.Sequence(datasets.Value("float32")),
        }
    )
    for name, group in sorted(by_dataset.items()):
        ds = datasets.Dataset.from_dict(
            {
                "item_id": [r.item_id for r in group],
                "freq": [r.freq for r in group],
                "target": [r.values.tolist() for r in group],
            },
            features=features,
        )
        ds.save_to_disk(str(out_root / name))
        counts[name] = len(group)
    return counts
