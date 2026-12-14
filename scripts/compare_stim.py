"""Compare Stim and Aer on data-qubit-only depolarizing noise."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.stim_validation import run_stim_comparison  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-check compatible depolarizing runs in Stim and Aer.")
    parser.add_argument("--aer-shots", type=int, default=1024)
    parser.add_argument("--stim-shots", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "stim_comparison.csv",
    )
    args = parser.parse_args()
    if args.aer_shots <= 0 or args.stim_shots <= 0:
        parser.error("--aer-shots and --stim-shots must be positive")

    results = run_stim_comparison(
        aer_shots=args.aer_shots,
        stim_shots=args.stim_shots,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(
        f"Wrote {len(results)} comparisons to {args.output}; "
        f"{int(results['within_three_combined_se'].sum())}/{len(results)} "
        "are within three combined standard errors."
    )


if __name__ == "__main__":
    main()
