# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["gluonts==0.16.2", "omegaconf", "requests", "setuptools==80.9.0"]
# ///

from itertools import islice
from pathlib import Path

import numpy as np
from gluonts.dataset.repository import get_dataset
from omegaconf import OmegaConf


def main():
    config = OmegaConf.load("conf/config.yaml")
    root = Path(config.data.real_source_root)
    root.mkdir(parents=True, exist_ok=True)
    for source in config.data.real_sources:
        dataset = get_dataset(source.name)
        windows = np.stack(
            [series["target"][:128] for series in islice(dataset.train, 500)]
        )
        np.savez_compressed(source.path, data=windows)
        print(source.name, windows.shape)


if __name__ == "__main__":
    main()
