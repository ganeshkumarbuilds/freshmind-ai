"""Run deterministic preprocessing on the pinned training dataset."""

import argparse
import json
import logging
from pathlib import Path

from freshmind.data.acquisition import settings
from freshmind.preprocessing.pipeline import preprocess
from freshmind.preprocessing.reporting import write_report


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    defaults = settings(root / "configs" / "preprocessing.toml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scope", choices=("sample", "development"), default="development"
    )
    parser.add_argument("--cutoff", default=defaults["latest_development_cutoff"])
    parser.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    output_root = (root / defaults["output_root"]).resolve()
    output_dir = None
    if args.output_dir is not None:
        output_dir = args.output_dir.resolve()
        try:
            output_dir.relative_to(output_root)
        except ValueError:
            parser.error("--output-dir must remain under the processed data directory")

    try:
        result = preprocess(
            root,
            scope=args.scope,
            cutoff=args.cutoff,
            batch_size=args.batch_size,
            output_dir=output_dir,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    write_report(root)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "scope",
                    "selected_date_range",
                    "input_rows",
                    "accepted_rows",
                    "rejected_rows",
                    "warning_rows",
                    "hourly_rows",
                    "output_sha256",
                    "runtime",
                    "artifact_directory",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
