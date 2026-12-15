"""Export the two test-set tables after input_bench.py verify has succeeded."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


INPUTS = {
    "inputs/nearest_three.py:prepare": "Nearest three",
    "inputs/closest_approach_three.py:prepare": "Closest approach",
    "inputs/hold_positions.py:prepare": "Frozen positions",
    "inputs/reachability_selector.py:prepare": "Reachability",
    "inputs/imitation_learning.py:prepare": "Imitation MLP",
    "inputs/adaptive_gating.py:prepare_heuristic": "Clearance gate",
    "inputs/adaptive_gating.py:prepare": "Learned gate",
}
PPO = "inputs/adaptive_ppo.py:prepare"
FIELDS = ("replay_p95_ms", "loop_p95_ms", "safe", "contacts", "solver_stops", "misses")


def aggregate(run):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    cases = set(manifest["cases"])
    if not (
        manifest["state"] == "complete"
        and manifest["split"] == "test"
        and len(cases) == 128
        and not manifest["prefix_steps"]
        and manifest["repeats"] == 1
        and manifest["baselines"] == ["acados"]
        and set(manifest["candidates"]) == set(INPUTS) | {PPO}
        and set(manifest["solver_candidates"]) == {PPO}
    ):
        raise ValueError(
            "Expected the complete paired team test run, including the PPO hook"
        )

    groups = defaultdict(list)
    with (run / "summary.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if any(
                int(row[k]) for k in ("input_errors", "solver_errors", "invalid_plans")
            ):
                raise ValueError(f"Unexpected integration error in {row['case']}")
            groups[row["candidate"], row["arm"], row["mode"]].append(row)

    results = {}
    baseline = None
    for candidate in [*INPUTS, PPO]:
        for arm in ("A", "B"):
            replay, loop = [
                groups[candidate, arm, m] for m in ("replay", "closed_loop")
            ]
            for group in (replay, loop):
                if len(group) != len(cases) or {r["case"] for r in group} != cases:
                    raise ValueError(
                        f"Missing or duplicate episodes for {candidate} {arm}"
                    )
            if any(int(r["attempts"]) != 100 for r in replay):
                raise ValueError("Each replay must cover all 100 states")
            outcomes = {
                r["case"]: (r["episode_outcome"], int(r["collided_steps"]))
                for r in loop
            }
            if arm == "A":
                if baseline is not None and outcomes != baseline:
                    raise ValueError("Full-input outcomes differ across pairs")
                baseline = outcomes
            if any(
                status not in {"complete", "collision", "solver_failed", "goal_missed"}
                for status, _ in outcomes.values()
            ):
                raise ValueError(f"Unclassified outcome for {candidate}")
            results[candidate, arm] = dict(
                replay_p95_ms=mean(float(r["p95_total_ms"]) for r in replay),
                loop_p95_ms=mean(float(r["p95_total_ms"]) for r in loop),
                safe=sum(r["episode_success"] == "True" for r in loop),
                contacts=sum(n > 0 for _, n in outcomes.values()),
                solver_stops=sum(s == "solver_failed" for s, _ in outcomes.values()),
                misses=sum(s == "goal_missed" for s, _ in outcomes.values()),
                replay_discs=mean(float(r["mean_mpc_obstacles"]) for r in replay),
                loop_calls=sum(int(r["attempts"]) for r in loop),
            )
    return results


def format_rows(rows, fields=FIELDS):
    # Only safe arrivals are maximized. Mark every tie at the displayed precision.
    data = [
        [
            f"{row[k]:.2f}"
            if k.endswith("_ms") or k == "replay_discs"
            else str(int(row[k]))
            for k in fields
        ]
        for row in rows.values()
    ]
    best = [
        (max if key == "safe" else min)(col, key=float)
        for key, col in zip(fields, zip(*data))
    ]
    for name, cells in zip(rows, data):
        formatted = [r"\best{" + v + "}" if v == b else v for v, b in zip(cells, best)]
        yield " & ".join([name, *formatted]) + r" \\"


def export(results, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "paired.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["candidate", "arm", *next(iter(results.values()))])
        for (candidate, arm), row in results.items():
            writer.writerow([candidate, arm, *row.values()])
    # Average the seven paired baseline timings. Outcomes match scene by scene.
    input_fields = ("replay_discs", *FIELDS[:-1])
    reference = {k: mean(results[c, "A"][k] for c in INPUTS) for k in input_fields}
    inputs = {"Full forecasts": reference}
    inputs.update({label: results[c, "B"] for c, label in INPUTS.items()})
    solvers = {
        "Standard acados": results[PPO, "A"],
        "Multi-Step PPO": results[PPO, "B"],
    }
    for filename, rows, fields in (
        ("input_rows", inputs, input_fields),
        ("solver_rows", solvers, FIELDS),
    ):
        content = "\n".join(format_rows(rows, fields)) + "\n"
        (out / (filename + ".tex")).write_text(content, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(aggregate(args.run), args.out)
