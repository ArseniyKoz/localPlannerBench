"""Run and verify the standard replay and closed-loop development comparisons."""

import argparse
import json
from pathlib import Path

from methods.imitation_learning.evaluate import MLP, METHODS
from tools.input_bench import PYTHON, command, runtime_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--smoke", action="store_true", help="five frames in one development scene"
    )
    scope.add_argument(
        "--validation",
        type=Path,
        help="evaluate only validation scenes in this training report",
    )
    args = parser.parse_args()
    candidates = ["--candidate", MLP]
    selection = []
    if args.smoke:
        selection = ["--case", "crossing-n04-s01", "--steps", "5"]
    elif args.validation:
        report = json.loads(args.validation.read_text(encoding="utf-8"))
        selection = [
            value
            for case in report["validation"]["scenes"]
            for value in ("--case", case)
        ]
    else:
        for candidate, arm in METHODS.values():
            if arm == "B" and candidate != MLP:
                candidates.extend(("--candidate", candidate))
    env = runtime_env()
    command(
        PYTHON,
        "-B",
        "-m",
        "plannerbenchmark.exec.input_ab",
        "--split",
        "dev",
        "--out",
        args.out,
        *candidates,
        *selection,
        env=env
    )
    command(
        PYTHON, "-B", "-m", "plannerbenchmark.exec.verify_inputs", args.out, env=env
    )


if __name__ == "__main__":
    main()
