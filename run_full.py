from __future__ import annotations

import argparse
from pathlib import Path

from nemad_reliability.full_study import run_full_study


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run the frozen NEMAD chemical-domain reliability study."
    )
    parser.add_argument(
        "--config", type=Path, default=root / "config" / "full.yaml",
        help="Path to the full-study YAML configuration.",
    )
    parser.add_argument(
        "--source-repo", type=Path, required=True,
        help="Local NEMAD-MagneticML clone at the frozen commit.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace an existing configured output directory.",
    )
    args = parser.parse_args()
    result = run_full_study(
        config_path=args.config,
        source_repo=args.source_repo,
        overwrite=args.overwrite,
    )
    print(result)


if __name__ == "__main__":
    main()
