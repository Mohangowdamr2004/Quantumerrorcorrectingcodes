"""Run the default benchmark and save its results as CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.qec_benchmark import run_sweep  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the five-code QEC benchmark.")
    parser.add_argument("--shots", type=int, default=1024, help="Logical-error shots per point.")
    parser.add_argument("--fidelity-shots", type=int, default=64, help="Bell-fidelity shots per point.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "benchmark_results.csv")
    args = parser.parse_args()
    if args.shots <= 0 or args.fidelity_shots <= 0:
        parser.error("--shots and --fidelity-shots must be positive")

    results = run_sweep(
        shots=args.shots,
        fidelity_shots=args.fidelity_shots,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"Wrote {len(results)} benchmark points to {args.output}")


if __name__ == "__main__":
    main()
