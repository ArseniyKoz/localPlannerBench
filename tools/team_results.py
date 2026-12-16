"""Export the two test-set tables after input_bench.py verify has succeeded."""

import argparse
import csv
import hashlib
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
REACH_GRPO = "inputs/reachability_grpo.py:prepare"
SOLVERS = (GRPO, REACH_GRPO)
FIELDS = ("replay_p95_ms", "loop_p95_ms", "safe", "contacts", "solver_stops", "misses")


def validate_policies(manifest, candidates):
    if not candidates.intersection(SOLVERS):
        return
    weights = Path(__file__).resolve().parents[1] / "inputs/grpo_guided_sqp.npz"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    for name in candidates.intersection(SOLVERS):
        policy = manifest.get("solver_candidates", {}).get(name, {})
        if (
            policy.get("method") != "grpo_guided_sqp"
            or policy.get("weights_sha256") != digest
            or policy.get("max_iter") != 40
        ):
            raise ValueError(f"Unverified GRPO policy for {name}")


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
    ):
        raise ValueError(
            f"Expected a complete paired test run for {sorted(candidates)}"
        )

    validate_policies(manifest, candidates)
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


def aggregate(run, v2_run=None, solver_run=None):
    candidates = set(INPUTS)
    if solver_run is None:
        candidates.update(SOLVERS)
    if v2_run is not None:
        candidates.remove(V2)
    manifest, groups = read_groups(run, candidates)
    for folder, methods, label in (
        (v2_run, {V2}, "Reachability v2"),
        (solver_run, set(SOLVERS), "GRPO"),
    ):
        if folder is None:
            continue
        extra, additional = read_groups(folder, methods)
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
                raise ValueError(f"{label} run differs in {key}")
        groups.update(additional)

    return summarize(manifest, groups, [*INPUTS, *SOLVERS])


def summarize(manifest, groups, candidates):
    cases = set(manifest["cases"])
    results = {}
    baseline = None
    for candidate in candidates:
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
    if all((c, "B") in results for c in INPUTS):
        export_inputs(results, out)
    export_solvers(results, out)


def export_inputs(results, out):
    # Average the paired baseline timings for the displayed selectors.
    input_fields = ("replay_discs", *FIELDS[:-1])
    displayed = {c: name for c, name in INPUTS.items() if c != V2}
    displayed["inputs/reachability_selector.py:prepare"] = "Reachability"
    reference = {k: mean(results[c, "A"][k] for c in displayed) for k in input_fields}
    inputs = {"Full forecasts": reference}
    inputs.update({label: results[c, "B"] for c, label in displayed.items()})
    (out / "input_rows.tex").write_text(
        "\n".join(format_rows(inputs, input_fields)) + "\n", encoding="utf-8"
    )


def export_solvers(results, out):
    solver_fields = ("replay_discs", *FIELDS)
    solver_baseline = {
        k: mean(results[c, "A"][k] for c in SOLVERS) for k in solver_fields
    }
    solver_rows = [solver_baseline, results[GRPO, "B"], results[REACH_GRPO, "B"]]
    (out / "solver_rows.tex").write_text(
        "\n".join(solver_table(solver_rows)) + "\n", encoding="utf-8"
    )


def solver_table(rows):
    """Render one metric per row. Ties at the displayed precision share emphasis."""
    for key, label in (
        ("replay_discs", "Mean discs in replay"),
        ("replay_p95_ms", "Replay p95 (ms)"),
        ("loop_p95_ms", "Closed-loop p95 (ms)"),
        ("safe", "Safe arrivals"),
        ("contacts", "Runs with collisions"),
        ("solver_stops", "Solver failures"),
        ("misses", "Missed goals"),
        ("rate", "Success rate"),
    ):
        if key in ("safe", "rate"):
            yield r"\midrule"
        if key == "rate":
            values = [f"{100 * row['safe'] / 128:.2f}" for row in rows]
        elif key.endswith("_ms") or key == "replay_discs":
            values = [f"{row[key]:.2f}" for row in rows]
        else:
            values = [str(int(row[key])) for row in rows]
        best = (max if key in ("safe", "rate") else min)(values, key=float)
        cells = []
        for value in values:
            text = value + (r"\%" if key == "rate" else "")
            cells.append(r"\best{" + text + "}" if value == best else text)
        yield " & ".join([label, *cells]) + r" \\"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--v2-run",
        type=Path,
        help="Use a separate verified v2 run with matching scenes and settings",
    )
    parser.add_argument(
        "--solver-run",
        type=Path,
        help="Paired test run with full-input and reachability GRPO",
    )
    parser.add_argument(
        "--solvers-only",
        action="store_true",
        help="Export the GRPO table without an input-selection run",
    )
    args = parser.parse_args()
    if args.solvers_only:
        if args.solver_run or args.v2_run:
            parser.error("--solvers-only takes just the paired GRPO run")
        manifest, groups = read_groups(args.run, set(SOLVERS))
        export(summarize(manifest, groups, SOLVERS), args.out)
    else:
        export(aggregate(args.run, args.v2_run, args.solver_run), args.out)
