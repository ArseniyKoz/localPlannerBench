"""Export the two test-set tables after input_bench.py verify has succeeded."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


V2 = "inputs/reach_screen.py:prepare"
INPUTS = {
    "inputs/reachability_selector.py:prepare": "Reachability v1",
    V2: "Reachability v2",
    "inputs/imitation_learning.py:prepare": "Imitation MLP",
    "inputs/adaptive_gating.py:prepare_heuristic": "Clearance gate",
    "inputs/adaptive_gating.py:prepare": "Learned gate",
}
GRPO = "inputs/grpo_guided_sqp.py:prepare"
FIELDS = ("replay_p95_ms", "loop_p95_ms", "safe", "contacts", "solver_stops", "misses")


def read_groups(run, candidates):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if not (
        manifest["state"] == "complete"
        and manifest["split"] == "test"
        and len(manifest["cases"]) == 128
        and not manifest["prefix_steps"]
        and manifest["repeats"] == 1
        and manifest["baselines"] == ["acados"]
        and candidates <= set(manifest["candidates"])
        and (
            GRPO not in candidates or set(manifest.get("solver_candidates", {})) == {GRPO}
        )
    ):
        raise ValueError(
            f"Expected a complete paired test run for {sorted(candidates)}"
        )

    groups = defaultdict(list)
    with (run / "summary.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["candidate"] not in candidates:
                continue
            if any(
                int(row[k]) for k in ("input_errors", "solver_errors", "invalid_plans")
            ):
                raise ValueError(f"Unexpected integration error in {row['case']}")
            groups[row["candidate"], row["arm"], row["mode"]].append(row)

    return manifest, groups


def aggregate(run, v2_run=None):
    candidates = set(INPUTS) | {GRPO}
    if v2_run is not None:
        candidates.remove(V2)
    manifest, groups = read_groups(run, candidates)
    if v2_run is not None:
        extra, additional = read_groups(v2_run, {V2})
        for key in (
            "cases",
            "planner_sha256",
            "acados_revision",
            "cpu",
            "cpu_affinity",
            "threads",
            "packages",
            "seed",
        ):
            if manifest[key] != extra[key]:
                raise ValueError(f"Reachability v2 run differs in {key}")
        groups.update(additional)

    cases = set(manifest["cases"])
    results = {}
    baseline = None
    for candidate in [*INPUTS, GRPO]:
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
    # Average the paired baseline timings for the displayed selectors. Outcomes match scene by scene.
    input_fields = ("replay_discs", *FIELDS[:-1])
    displayed = {c: name for c, name in INPUTS.items() if c != V2}
    displayed["inputs/reachability_selector.py:prepare"] = "Reachability"
    reference = {k: mean(results[c, "A"][k] for c in displayed) for k in input_fields}
    inputs = {"Full forecasts": reference}
    inputs.update({label: results[c, "B"] for c, label in displayed.items()})
    solvers = {
        "Standard acados": results[GRPO, "A"],
        "GRPO-Guided SQP": results[GRPO, "B"],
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
    parser.add_argument(
        "--v2-run",
        type=Path,
        help="Use a separate verified v2 run with matching scenes and settings",
    )
    args = parser.parse_args()
    export(aggregate(args.run, args.v2_run), args.out)
