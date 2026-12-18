"""Audit both pinned files, sample training series and publish aggregate results."""

import argparse
import logging
import sys
from pathlib import Path

from freshmind.data.acquisition import settings
from freshmind.data.pipeline import validate
from freshmind.data.report import write_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.toml"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--repeat-sample",
        action="store_true",
        help="Repeat membership selection and verify identical Parquet bytes",
    )
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    config = settings(args.config)
    report = Path(config["report"])
    try:
        result = validate(
            config, args.batch_size or config["batch_size"], args.repeat_sample
        )
    except (ValueError, OSError) as exc:
        logging.error(
            "event=validation_incomplete reason=%s detail=%s", type(exc).__name__, exc
        )
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            "# FreshRetailNet-50K acquisition and data quality\n\n"
            f"**INCOMPLETE** for revision `{config['revision']}`. "
            f"The run stopped with {type(exc).__name__}. See local validation logs. "
            "Phase 4 readiness has not been established by this run.\n",
            encoding="utf-8",
        )
        return 1
    write_report(report, result)
    logging.info(
        "event=validation_complete status=%s rows=%d sample_rows=%d",
        result["validation_status"],
        result["train"]["rows"],
        result["sample"]["rows"],
    )
    return int(result["validation_status"] not in ("PASS", "WARNING"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
