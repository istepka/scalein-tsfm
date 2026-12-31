import argparse
import json
from pathlib import Path

import numpy as np

from src.data.gifteval import train_regions as tr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=Path("data/giftevalpretrain_full"),
    )
    parser.add_argument(
        "--monash-root",
        type=Path,
        default=Path("data/monash_eval"),
    )
    parser.add_argument(
        "--m4-root",
        type=Path,
        default=Path("data/m4_official"),
    )
    parser.add_argument(
        "--out-root", type=Path, default=Path("data/giftevalpretrain_trainsplit")
    )
    return parser.parse_args()


def audit(regions: list[tr.TrainRegion]) -> dict:

    margins = []
    for region in regions:
        if not region.evaluated:
            continue
        limit = tr.train_end_index(
            region.canonical_length, region.official_horizon, region.validation_size
        )
        if len(region.values) > limit:
            raise ValueError(
                f"{region.dataset}/{region.item_id}: train region of "
                f"{len(region.values)} points reaches past its limit of {limit}"
            )
        margins.append(region.canonical_length - len(region.values))
    return {
        "n_series": len(regions),
        "n_evaluated_series": len(margins),
        "min_reserved_points": int(np.min(margins)),
        "median_reserved_points": float(np.median(margins)),
    }


def link_canonical(corpus_root: Path, out_root: Path) -> int:

    out_root.mkdir(parents=True, exist_ok=True)
    linked = 0
    for source in sorted(corpus_root.iterdir()):
        destination = out_root / source.name
        if destination.exists() or destination.is_symlink():
            continue
        destination.symlink_to(source.resolve())
        linked += 1
    return linked


def main() -> None:
    args = parse_args()
    regions = tr.monash_and_m4_regions(args.monash_root, args.m4_root)
    regions.extend(tr.favorita_regions(args.corpus_root))
    summary = audit(regions)

    counts = tr.write_regions(regions, args.out_root)
    summary["linked_canonical_dirs"] = link_canonical(args.corpus_root, args.out_root)
    summary["emitted"] = counts
    (args.out_root / "train_regions_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
