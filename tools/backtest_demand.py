"""Compare stored predictions locally. Accept a private Store export or training row array."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument(
        "--historical",
        action="store_true",
        help="Include legacy aligned-day rows for exploration only",
    )
    parser.add_argument("--rated-kw", type=float, default=3.0)
    args = parser.parse_args()
    if args.rated_kw <= 0:
        parser.error("rated power must be positive")
    path = Path(__file__).parents[1] / "custom_components/load_need_predictor/evaluation.py"
    spec = importlib.util.spec_from_file_location("evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = json.loads(args.input.read_text()) if args.input else json.load(sys.stdin)
    loads = [{"training": data}] if isinstance(data, list) else data.get("data", data).values()
    for i, load in enumerate(loads, 1):
        print(
            json.dumps(
                {
                    "load": i,
                    "unit": "min",
                    "forward_only": not args.historical,
                    "models": module.backtest(
                        load.get("training", []), args.rated_kw, forward_only=not args.historical
                    ),
                    "reserve_kwh": module.reserve_metrics(load.get("validation", {})),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
