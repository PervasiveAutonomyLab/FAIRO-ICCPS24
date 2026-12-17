from __future__ import annotations

import argparse
import logging
from pathlib import Path

from fairo.bridge import SimulinkTCPServer
from fairo.core.state import RunContext
from fairo.apps.water.controller import WaterController


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="FAIRO water-distribution HITL controller")
    p.add_argument("--method", choices=["options", "rr", "avg"], default="options")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--warmup", type=int, default=1200)
    p.add_argument("--save-at", type=int, default=30000)
    p.add_argument("--output-dir", type=Path, default=Path("experiments/outputs/water"))
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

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
    controller = WaterController(ctx)
    server = SimulinkTCPServer(controller, host=args.host, port=args.port)
    print(
        f"FAIRO water controller ready — method={args.method} on {args.host}:{args.port}\n"
        f"Open a model under matlab/water/ (e.g. Shared.slx / watertankscheduling.slx)."
    )
    server.run()


if __name__ == "__main__":
    main()
