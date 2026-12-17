"""CLI: fairo-house --method options|rr|avg|single_dqn"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from fairo.bridge import SimulinkTCPServer
from fairo.core.state import RunContext
from fairo.apps.house.controller import HouseController
import fairo.methods  # noqa: F401  ensure method registration


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FAIRO smart-home HITL controller (MATLAB/Simulink TCP)."
    )
    p.add_argument(
        "--method",
        choices=["options", "rr", "avg", "single_dqn"],
        default="options",
        help="Decision method (default: options = FAIRO)",
    )
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--warmup", type=int, default=1200)
    p.add_argument("--save-at", type=int, default=30000)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/outputs/house"),
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    ctx = RunContext(
        method=args.method,
        host=args.host,
        port=args.port,
        warmup_steps=args.warmup,
        save_at_step=args.save_at,
        output_dir=args.output_dir,
    )
    controller = HouseController(ctx)
    server = SimulinkTCPServer(controller, host=args.host, port=args.port)
    print(
        f"FAIRO house controller ready — method={args.method}, "
        f"listening on {args.host}:{args.port}\n"
        f"Open matlab/house/House_Model_03_02_2023.slx and start simulation."
    )
    server.run()


if __name__ == "__main__":
    main()
