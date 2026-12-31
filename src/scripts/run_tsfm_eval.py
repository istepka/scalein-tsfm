import collections
import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from src.eval import predict, score, suites
from src.eval.protocol import build_forecaster
from src.metrics import accuracy


def score_native(
    forecaster, series, batch_size: int, global_norm: bool, save_forecasts: bool
) -> tuple[list[dict], list[pd.DataFrame]]:

    rows, frames = [], []
    for subset, items in _by_subset(series).items():
        forecasts = predict.run(
            forecaster, items, global_norm=global_norm, batch_size=batch_size
        )
        metrics = score.score(forecasts, items)
        rows.append(
            {
                "subset": subset,
                "freq": _freq(items),
                "n_series": len(items),
                **_pool(metrics),
            }
        )
        if save_forecasts:
            context, valid = forecasts.history, forecasts.history_mask
            context_len = valid.sum(axis=1)
            context_mean = (context * valid).sum(axis=1) / context_len
            centered = (context - context_mean[:, None]) * valid
            frames.append(
                pd.DataFrame(
                    {
                        "subset": subset,
                        "item_id": forecasts.item_ids,
                        "mae": metrics["mae"],
                        "mase": metrics["mase"],
                        "wql_num": metrics["wql_num"],
                        "wql_den": metrics["wql_den"],
                        "sigma_context": np.sqrt(
                            (centered**2).sum(axis=1) / context_len
                        ),
                        "sigma_history": [np.nanstd(item.history) for item in items],
                        "context_len": context_len.astype(int),
                        "history_len": [
                            int(np.isfinite(item.history).sum()) for item in items
                        ],
                    }
                )
            )
    return rows, frames


def score_fixed(forecaster, series, batch_size: int, global_norm: bool) -> list[dict]:

    rows = []
    for subset, items in _by_subset(series).items():
        kept, dropped = predict.as_fixed_windows(
            items, forecaster.context_length, forecaster.horizon
        )
        if not kept:
            rows.append(
                {
                    "subset": subset,
                    "freq": _freq(items),
                    "n_series": 0,
                    "n_dropped": dropped,
                }
            )
            continue
        forecasts = predict.run(
            forecaster, kept, global_norm=global_norm, batch_size=batch_size
        )
        metrics = score.score(forecasts, kept)
        rows.append(
            {
                "subset": subset,
                "freq": _freq(items),
                "n_series": len(kept),
                "n_dropped": dropped,
                **_pool(metrics),
            }
        )
    return rows


def score_rolling(forecaster, series, cfg) -> list[dict]:

    rows = []
    horizon = min(int(cfg.rolling.horizon), forecaster.horizon)
    needed = horizon + (int(cfg.rolling.n_windows) - 1) * int(cfg.rolling.stride) + 1
    for subset, items in _by_subset(series).items():
        usable = [
            item for item in items if len(item.history) + len(item.actual) >= needed
        ]
        if not usable:
            rows.append(
                {
                    "subset": subset,
                    "freq": _freq(items),
                    "n_series": 0,
                    "skipped": "too short",
                }
            )
            continue
        sample = usable[: int(cfg.rolling.max_series_per_subset)]
        rolling = predict.run_rolling(
            forecaster,
            sample,
            horizon=horizon,
            stride=int(cfg.rolling.stride),
            n_windows=int(cfg.rolling.n_windows),
            global_norm=bool(cfg.global_norm),
            batch_size=int(cfg.batch_size),
        )
        rows.append(
            {
                "subset": subset,
                "freq": _freq(items),
                "n_series": len(sample),
                "n_too_short": len(items) - len(usable),
                **score.score_stability(rolling),
            }
        )
    return rows


def _by_subset(series):
    grouped = collections.defaultdict(list)
    for item in series:
        grouped[item.subset].append(item)
    return dict(sorted(grouped.items()))


def _freq(items) -> str:

    labels = sorted({item.freq for item in items if item.freq is not None})
    if not labels:
        return "none"
    if len(labels) > 1:
        raise ValueError(f"subset {items[0].subset!r} mixes frequencies {labels}")
    return labels[0]


def _pool(metrics):
    return accuracy.pool(metrics)


def adopt_run_config(cfg: DictConfig) -> None:

    resolved = Path(cfg.run_dir) / "resolved_config.yaml"
    if not resolved.is_file():
        raise FileNotFoundError(f"no resolved_config.yaml in {cfg.run_dir}")
    run_cfg = OmegaConf.load(resolved)
    cfg.model = run_cfg.model
    cfg[cfg.model] = run_cfg[cfg.model]
    cfg.condition = run_cfg.condition
    cfg.seed = run_cfg.seed

    cfg.global_norm = run_cfg.global_norm if "global_norm" in run_cfg else False
    print(f"model skeleton adopted from {resolved}", flush=True)


@hydra.main(version_base=None, config_path="../../conf", config_name="eval")
def main(cfg: DictConfig) -> None:
    if cfg.run_dir is not None:
        adopt_run_config(cfg)
    checkpoint = Path(cfg.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"no checkpoint at {checkpoint}")
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    forecaster = build_forecaster(cfg, checkpoint, cfg.device)
    print(
        f"{cfg.model}: context {forecaster.context_length}, native horizon "
        f"{forecaster.horizon}, {len(forecaster.quantiles)} quantiles",
        flush=True,
    )

    roots = OmegaConf.to_container(cfg.roots, resolve=True)
    records, forecast_frames = [], []
    for suite in cfg.suites:
        series = suites.load_suite(suite, roots)
        print(f"{suite}: {len(series)} series", flush=True)
        for mode in cfg.modes:
            if mode == "native":
                rows, frames = score_native(
                    forecaster,
                    series,
                    int(cfg.batch_size),
                    bool(cfg.global_norm),
                    bool(cfg.save_forecasts),
                )
                forecast_frames.extend(frame.assign(suite=suite) for frame in frames)
            elif mode == "fixed":
                rows = score_fixed(
                    forecaster, series, int(cfg.batch_size), bool(cfg.global_norm)
                )
            elif mode == "rolling":
                rows = score_rolling(forecaster, series, cfg)
            else:
                raise ValueError(f"unknown mode {mode!r}")
            for row in rows:
                records.append({"suite": suite, "mode": mode, **row})
            print(f"  {mode}: {len(rows)} subsets scored", flush=True)

    table = pd.DataFrame(records)

    table.insert(0, "seed", cfg.seed)
    table.insert(0, "condition", cfg.condition)
    table.insert(0, "model", cfg.model)
    table.to_csv(out_dir / "eval_by_subset.csv", index=False)
    if cfg.save_forecasts:
        forecasts = pd.concat(forecast_frames, ignore_index=True)
        forecasts.insert(0, "seed", cfg.seed)
        forecasts.insert(0, "condition", cfg.condition)
        forecasts.insert(0, "model", cfg.model)
        forecasts.to_parquet(out_dir / "forecasts_native.parquet", index=False)
        print(f"wrote {out_dir / 'forecasts_native.parquet'}")

    summary = {}
    for (suite, mode), group in table.groupby(["suite", "mode"]):
        counts = group.get("n_series", pd.Series(dtype=float)).fillna(0)
        total = float(counts.sum())
        entry = {"n_series": total, "n_subsets": len(group)}
        for column in group.columns:
            if column in ("suite", "mode", "subset", "skipped") or total == 0:
                continue
            values = pd.to_numeric(group[column], errors="coerce")
            usable = values.notna() & (counts > 0)
            if usable.any():
                entry[column] = float(
                    (values[usable] * counts[usable]).sum() / counts[usable].sum()
                )
        summary[f"{suite}/{mode}"] = entry
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nwrote {out_dir / 'eval_by_subset.csv'}")
    print(f"wrote {out_dir / 'eval_summary.json'}")


if __name__ == "__main__":
    main()
