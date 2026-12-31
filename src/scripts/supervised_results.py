import json
from pathlib import Path

import pandas as pd


def main():
    root = Path("outputs/supervised")
    rows = []
    seasonal = {}
    for path in sorted(root.glob("*/*/*/standard/seed*/metrics_by_benchmark.json")):
        report = json.loads(path.read_text())
        for benchmark, scores in report["test_by_benchmark"].items():
            rows.append(
                {
                    "model": report["model"],
                    "frequency": report["frequency"],
                    "benchmark": benchmark,
                    "condition": report["condition"],
                    "seed": int(path.parent.name.removeprefix("seed")),
                    "mase": scores["model_mase"],
                    "wql": scores["model_wql"],
                }
            )
            key = (benchmark, report["frequency"])
            seasonal[key] = {
                "benchmark": benchmark,
                "frequency": report["frequency"],
                "model": "seasonal_naive",
                "mase": scores["seasonal_naive_mase"],
                "wql": scores["seasonal_naive_wql"],
            }

    results = pd.DataFrame(rows)
    results.to_csv(root / "per_seed.csv", index=False)
    keys = ["model", "benchmark", "condition"]
    metrics = ["mase", "wql"]
    per_frequency = results.groupby([*keys, "frequency"])[metrics].agg(["mean", "std"])
    per_frequency.to_csv(root / "by_frequency.csv")
    by_seed = results.groupby([*keys, "seed"])[metrics].mean()
    by_seed.groupby(keys)[metrics].agg(["mean", "std"]).to_csv(root / "summary.csv")

    references = list(seasonal.values())
    for path in sorted((root / "baselines").glob("*_000-of-001.json")):
        run = json.loads(path.read_text())
        rows = run["rows"]
        count = sum(row["mase_n"] for row in rows)
        mase = sum(row["mase"] * row["mase_n"] for row in rows if row["mase_n"])
        wql = sum(row["wql_num"] for row in rows) / sum(row["wql_den"] for row in rows)
        references.append(
            {
                "benchmark": run["suite"],
                "frequency": run["frequency"],
                "model": run["baseline"],
                "mase": mase / count,
                "wql": wql,
            }
        )
    baselines = pd.DataFrame(references)
    baselines.to_csv(root / "baselines_by_frequency.csv", index=False)
    baselines.groupby(["model", "benchmark"])[metrics].mean().to_csv(
        root / "baselines.csv"
    )


if __name__ == "__main__":
    main()
