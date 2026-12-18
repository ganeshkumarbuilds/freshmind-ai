"""Download or verify the pinned FreshRetailNet release."""

import argparse
import logging
from pathlib import Path

from freshmind.data.acquisition import download, settings

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.toml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download(settings(args.config))
