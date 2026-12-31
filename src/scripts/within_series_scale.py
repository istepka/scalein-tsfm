from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from src.data.gifteval import window_index as wi
from src.training.tsfm import resolve_window_index

OUTPUT = Path("outputs/within_series")
N_SERIES = 1000
N_WINDOWS = 50
MIN_OBSERVED = 0.9
REVIN_EPS = 1e-5
EXPONENTS = (1, 2)


@hydra.main(version_base=None, config_path="../../conf", config_name="tsfm_chronos2")
def main(cfg: DictConfig) -> None:
    rng = np.random.default_rng(cfg.seed)
    windows = resolve_window_index(cfg)
    population = (
        windows.split("train")[["dataset", "series_id"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    by_dataset = population.groupby("dataset").indices
    datasets = sorted(by_dataset)
    cache = wi.StandardizedSeriesCache(windows.corpus_root)

    context = cfg.window_index.context_length
    window_length = context + cfg.window_index.prediction_length
    rows, seen, n_rejected = [], set(), 0
    while len(rows) < N_SERIES:
        if len(seen) == len(population):
            raise ValueError("fewer than 1,000 eligible training series")
        members = by_dataset[datasets[int(rng.integers(len(datasets)))]]
        pick = int(members[int(rng.integers(len(members)))])
        if pick in seen:
            continue
        seen.add(pick)
        dataset = population.at[pick, "dataset"]
        series_id = population.at[pick, "series_id"]
        values = cache.window(dataset, series_id, 0, None).astype(np.float64)
        if values.ndim != 1:
            raise ValueError(f"{dataset}/{series_id} is not univariate")
        n_starts = len(values) - window_length + 1
        if n_starts < N_WINDOWS:
            n_rejected += 1
            continue
        finite = np.concatenate([[0], np.cumsum(np.isfinite(values))])
        n_observed = finite[context : context + n_starts] - finite[:n_starts]
        starts = np.flatnonzero(n_observed >= MIN_OBSERVED * context)
        if len(starts) < N_WINDOWS:
            n_rejected += 1
            continue
        chosen = rng.choice(starts, size=N_WINDOWS, replace=False)
        contexts = values[chosen[:, None] + np.arange(context)]
        scale = np.sqrt(np.nanvar(contexts, axis=1) + REVIN_EPS)
        row = {"dataset": dataset, "series_id": series_id, "length": len(values)}
        for p in EXPONENTS:
            weight = scale**p
            row[f"ratio_p90_p10_p{p}"] = np.quantile(weight, 0.9) / np.quantile(
                weight, 0.1
            )
            row[f"ratio_max_min_p{p}"] = weight.max() / weight.min()
        rows.append(row)
    per_series = pd.DataFrame(rows)

    summary = {
        "sampling": "dataset_balanced",
        "n_series": len(per_series),
        "n_datasets": per_series["dataset"].nunique(),
        "n_rejected_too_short": n_rejected,
        "windows_per_series": N_WINDOWS,
        "top_dataset": per_series["dataset"].value_counts().index[0],
        "top_dataset_share": per_series["dataset"].value_counts(normalize=True).iloc[0],
    }
    for p in EXPONENTS:
        for stat in ("ratio_p90_p10", "ratio_max_min"):
            for q in (0.1, 0.5, 0.9):
                column = f"{stat}_p{p}"
                summary[f"{column}_q{int(q * 100)}"] = per_series[column].quantile(q)
        summary[f"share_ratio_p90_p10_p{p}_above_2"] = (
            per_series[f"ratio_p90_p10_p{p}"] > 2
        ).mean()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = "within_series_window_scale"
    pd.DataFrame([summary]).to_csv(OUTPUT / f"{stem}.csv", index=False)
    per_series.to_csv(OUTPUT / f"{stem}_series.csv", index=False)
    for key, value in summary.items():
        print(f"{key}: {value:.4g}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()
