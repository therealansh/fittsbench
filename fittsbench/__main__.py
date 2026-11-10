"""Run with python -m fittsbench. Every command is offline."""

import argparse
import json
from pathlib import Path

from .analysis import build
from .experiments import record_response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("experiments/heldout.toml"))
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("analyze", "plan"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--model", action="append", help="Exact model ID; repeat for multiple models")
        sub.add_argument("--figures", action="store_true")
    record = subparsers.add_parser("record", help="Import a real model response without making an API call")
    record.add_argument("--bundle", type=Path, required=True)
    record.add_argument("--request-id", required=True)
    record.add_argument("--response", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "record":
            result = record_response(args.root.resolve(), args.bundle, args.request_id, args.response)
            print(json.dumps({"request_id": result["request_id"], "status": result["status"]}, indent=2))
            if result["status"] != "valid":
                parser.exit(1, f"Invalid response saved for audit: {result['error']}\n")
        else:
            config = args.config if args.config.is_absolute() else args.root / args.config
            print(json.dumps(build(args.root, config, args.model, args.figures), indent=2))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"FittsBench: {error}\n")


if __name__ == "__main__":
    main()
