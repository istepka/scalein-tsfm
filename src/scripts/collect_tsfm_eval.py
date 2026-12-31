import argparse
from pathlib import Path

import pandas as pd

ACCURACY_METRICS = ("mase", "wql", "crps", "nmse", "mae", "smape")
STABILITY_METRICS = ("excess_volatility", "sfpc")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def load_runs(eval_root: Path) -> pd.DataFrame:
    tables = sorted(eval_root.glob("*/eval_by_subset.csv"))
    if not tables:
        raise FileNotFoundError(f"no eval_by_subset.csv under {eval_root}")
    frames = []
    for path in tables:
        frame = pd.read_csv(path)
        frame["run"] = path.parent.name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def collapse(
    table: pd.DataFrame, metrics: tuple[str, ...], grain: tuple[str, ...]
) -> pd.DataFrame:

    present = [name for name in metrics if name in table.columns]
    counts = pd.to_numeric(table["n_series"], errors="coerce").fillna(0.0)
    keys = ("model", "condition", "seed", *grain, "mode")
    rows = []
    for values, group in table.groupby(list(keys)):
        weight = counts.loc[group.index]
        entry = dict(zip(keys, values))
        entry["n_series"] = float(weight.sum())
        for name in present:
            column = pd.to_numeric(group[name], errors="coerce")
            usable = column.notna() & (weight > 0)
            if usable.any():
                entry[name] = float(
                    (column[usable] * weight[usable]).sum() / weight[usable].sum()
                )
                entry[f"{name}_median"] = float(column[usable].median())
        rows.append(entry)
    return pd.DataFrame(rows)


def compare_conditions(
    per_run: pd.DataFrame, metrics: tuple[str, ...], grain: tuple[str, ...]
) -> pd.DataFrame:

    present = [
        name
        for base in metrics
        for name in (base, f"{base}_median")
        if name in per_run.columns
    ]
    per_run = per_run.assign(
        space=per_run["condition"].map(
            lambda name: "SIT" if name.endswith("normalized") else "RevIN"
        )
    )
    keys = ("model", *grain, "mode", "space")
    rows = []
    for values, group in per_run.groupby(list(keys)):
        entry = dict(zip(keys, values))
        entry["n_seeds"] = int(group["seed"].nunique())
        for name in present:
            column = pd.to_numeric(group[name], errors="coerce").dropna()
            entry[name] = float(column.mean()) if len(column) else float("nan")
            entry[f"{name}_std"] = (
                float(column.std(ddof=1)) if len(column) > 1 else float("nan")
            )
        rows.append(entry)
    return pd.DataFrame(rows)


def ratios(comparison: pd.DataFrame, metrics: tuple[str, ...], grain: tuple[str, ...]):

    present = [
        name
        for base in metrics
        for name in (base, f"{base}_median")
        if name in comparison.columns
    ]
    keys = ("model", *grain, "mode")
    rows = []
    for values, group in comparison.groupby(list(keys)):
        entry = dict(zip(keys, values))
        indexed = group.set_index("space")
        for name in present:
            if {"SIT", "RevIN"} <= set(indexed.index):
                revin = indexed.loc["RevIN", name]
                entry[name] = (
                    float(indexed.loc["SIT", name] / revin)
                    if pd.notna(revin) and revin
                    else float("nan")
                )
        rows.append(entry)
    return pd.DataFrame(rows)


def render_report(
    comparison: pd.DataFrame,
    ratio_table: pd.DataFrame,
    per_run: pd.DataFrame,
    grain: tuple[str, ...],
    title: str,
) -> str:

    def block(frame, columns, keys, label, note):
        present = [name for name in columns if name in frame.columns]
        present = [name for name in present if frame[name].notna().any()]
        if not present:
            return []

        frame = frame[frame[present].notna().any(axis=1)]
        if frame.empty:
            return []
        out = [f"## {label}", "", note, ""]
        out.append("| " + " | ".join((*keys, *present)) + " |")
        out.append("|" + "|".join(["---"] * (len(keys) + len(present))) + "|")
        for _, row in frame.sort_values(list(keys)).iterrows():
            cells = [str(row[key]) for key in keys]
            for name in present:
                value = row[name]
                cells.append("" if pd.isna(value) else f"{value:.4f}")
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
        return out

    metrics = ACCURACY_METRICS + STABILITY_METRICS
    medians = tuple(f"{name}_median" for name in metrics)
    keys = ("model", *grain, "mode", "space")

    lines = [f"# {title}", ""]
    runs = per_run[["model", "condition", "seed"]].drop_duplicates()
    lines.append(f"{len(runs)} runs scored, {per_run['seed'].nunique()} seeds.")
    lines.append("")
    lines.append("Every metric is lower-is-better. Values are the mean over seeds.")
    lines.append("")

    lines += block(
        comparison,
        metrics,
        keys,
        "Subset-weighted mean",
        "Subsets weighted by series count within each benchmark.",
    )
    lines += block(
        comparison,
        medians,
        keys,
        "Subset median",
        "Median across subsets, unweighted. Prefer this for nMSE, whose "
        "per-series denominator is unbounded and whose mean a single "
        "degenerate subset can dominate.",
    )
    lines += block(
        ratio_table,
        metrics + medians,
        ("model", *grain, "mode"),
        "SIT / RevIN",
        "Below 1 favors SIT.",
    )
    return "\n".join(lines)


GRAINS = {
    "main": (("suite",), "TSFM held-out evaluation by benchmark"),
    "frequency": (("freq",), "TSFM held-out evaluation by frequency"),
    "by_frequency": (
        ("suite", "freq"),
        "TSFM held-out evaluation by benchmark and frequency",
    ),
}


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir if args.output_dir is not None else args.eval_root
    out_dir.mkdir(parents=True, exist_ok=True)

    table = load_runs(args.eval_root)
    metrics = ACCURACY_METRICS + STABILITY_METRICS
    table.to_csv(out_dir / "eval_all_runs.csv", index=False)
    print(f"wrote {out_dir / 'eval_all_runs.csv'}")

    for label, (grain, title) in GRAINS.items():
        per_run = collapse(table, metrics, grain)
        comparison = compare_conditions(per_run, metrics, grain)
        ratio_table = ratios(comparison, metrics, grain)
        per_run.to_csv(out_dir / f"eval_by_run_{label}.csv", index=False)
        comparison.to_csv(out_dir / f"eval_comparison_{label}.csv", index=False)
        ratio_table.to_csv(out_dir / f"eval_ratio_{label}.csv", index=False)
        report = render_report(comparison, ratio_table, per_run, grain, title)
        (out_dir / f"eval_report_{label}.md").write_text(report)
        print(f"\n{report}")
        print(f"wrote {out_dir / f'eval_comparison_{label}.csv'}")
        print(f"wrote {out_dir / f'eval_ratio_{label}.csv'}")
        print(f"wrote {out_dir / f'eval_report_{label}.md'}")


if __name__ == "__main__":
    main()
