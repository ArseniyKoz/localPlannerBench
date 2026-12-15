"""Run calibration or fixed-policy evaluation using the existing A/B benchmark."""

import argparse
import hashlib
import json
from pathlib import Path

from inputs.adaptive_gating import ARTIFACTS
from methods.adaptive_gating.validate_candidates import THRESHOLDS
from tools.input_bench import PYTHON, command, runtime_env

HOLDOUT = Path("examples/point_robot/moving_obstacles/gating_holdout.yaml")
REFERENCE = "inputs/closest_approach_three.py:prepare"
HEURISTIC = "inputs/adaptive_gating.py:prepare_heuristic"
LEARNED = "inputs/adaptive_gating.py:prepare"
VALIDATION = {f"methods/adaptive_gating/validate_candidates.py:{name}": threshold
              for name, threshold in THRESHOLDS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "holdout"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "validation":
        model = json.loads((ARTIFACTS / "model.json").read_text(encoding="utf-8"))
        cases = [item for name in model["validation"]["cases"] for item in ("--case", name)]
        flags = ["--split", "dev", "--mode", "closed-loop", *cases]
        candidates = [HEURISTIC, *VALIDATION]
        verify_flags = []
    else:
        policy = json.loads((ARTIFACTS / "policy.json").read_text(encoding="utf-8"))
        model_sha = hashlib.sha256((ARTIFACTS / "model.json").read_bytes()).hexdigest()
        if policy["model_sha256"] != model_sha:
            raise ValueError("the model changed after choosing the score cutoff")
        flags = ["--suite", HOLDOUT, "--split", "test"]
        candidates = [REFERENCE, HEURISTIC, LEARNED]
        verify_flags = ["--suite", HOLDOUT]
    specs = [item for candidate in candidates for item in ("--candidate", candidate)]
    env = runtime_env()
    command(PYTHON, "-B", "-m", "plannerbenchmark.exec.input_ab", *flags, *specs,
            "--out", args.out, env=env)
    command(PYTHON, "-B", "-m", "plannerbenchmark.exec.verify_inputs", args.out,
            *verify_flags, env=env)


if __name__ == "__main__":
    main()
