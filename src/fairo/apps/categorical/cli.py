from __future__ import annotations

import argparse
import logging
from pathlib import Path

from fairo.core.state import RunContext
from fairo.apps.categorical.simulator import run_categorical_simulation


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description="FAIRO categorical shared-action simulator (offline, no MATLAB)."
    )
    p.add_argument(
        "--method",
        choices=["options", "rr", "avg", "single_dqn"],
        default="options",
    )
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/outputs/categorical"),
    )
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    ctx = RunContext(
        method=args.method,
        warmup_steps=args.warmup,
        output_dir=args.output_dir,
    )
    run_categorical_simulation(ctx, steps=args.steps, seed=args.seed)
    print(f"Done. Outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
