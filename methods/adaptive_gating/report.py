"""Select a cutoff on development and report the fixed-policy evaluation."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from inputs.adaptive_gating import ARTIFACTS
from methods.adaptive_gating.benchmark import HEURISTIC, HOLDOUT, LEARNED, REFERENCE, VALIDATION
from plannerbenchmark.exec.input_ab import file_hash


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def counts(rows):
    item = dict(scenes=len(rows))
    for key in ("p50_total_ms", "p95_total_ms", "mean_input_ms", "mean_mpc_obstacles"):
        item[key] = float(np.mean([float(row[key]) for row in rows]))
    for key in ("attempts", "failed", "deadline_misses", "safe_plans", "plan_collisions"):
        item[key] = sum(int(row[key]) for row in rows)
    if rows[0]["mode"] == "closed_loop":
        item.update(safe_goals=sum(row["episode_success"] == "True" for row in rows),
                    collision_episodes=sum(int(row["collided_steps"]) > 0 for row in rows))
    return item


def switches(rows):
    previous = {}
    eligible = full = changes = transitions = mode_changes = 0
    for row in rows:
        world = int(row["world_obstacles"])
        size = int(row["mpc_obstacles"])
        if world > 3:
            eligible += 1
            full += size == world
        frame, ids = int(row["frame"]), row["selected_ids"]
        if row["case"] in previous:
            last_frame, last_ids, last_size = previous[row["case"]]
            if frame != last_frame + 1:
                raise ValueError("unexpected closed-loop frame order")
            transitions += 1
            changes += ids != last_ids
            mode_changes += size != last_size
        previous[row["case"]] = (frame, ids, size)
    return dict(eligible_calls=eligible, full_among_eligible=full, consecutive_calls=transitions,
                slot_changes=changes, mode_changes=mode_changes)


def read_run(run, stage):
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads((ARTIFACTS / "model.json").read_text(encoding="utf-8"))
    if stage == "validation":
        candidates = {HEURISTIC, *VALIDATION}
        valid_scenes = set(manifest["cases"]) == set(config["validation"]["cases"])
        expected_modes = {"closed_loop"}
    else:
        candidates = {REFERENCE, HEURISTIC, LEARNED}
        valid_scenes = (manifest["suite_sha256"] == file_hash(HOLDOUT)
                        and len(manifest["cases"]) == 32
                        and {case["seed"] for case in manifest["cases"].values()} == {10, 11})
        expected_modes = {"replay", "closed_loop"}
    if (manifest["state"] != "complete" or manifest["prefix_steps"] is not None
            or manifest["repeats"] != 1 or set(manifest["candidates"]) != candidates
            or not valid_scenes or set(manifest["modes"]) != expected_modes):
        raise ValueError(f"unexpected benchmark configuration for {stage}")
    groups = defaultdict(list)
    for row in read_csv(run / "summary.csv"):
        groups[row["candidate"], row["arm"], row["mode"]].append(row)
    closed_calls = defaultdict(list)
    for row in read_csv(run / "calls.csv"):
        if row["mode"] == "closed_loop":
            closed_calls[row["candidate"], row["arm"]].append(row)
    return dict(
        manifest_sha256=file_hash(manifest_path), cpu_affinity=manifest["cpu_affinity"],
        elapsed_seconds=manifest["elapsed_seconds"],
        comparisons={candidate: {
            arm: {mode: {**counts(groups[candidate, arm, mode]),
                         **(switches(closed_calls[candidate, arm]) if mode == "closed_loop" else {})}
                  for mode in sorted(expected_modes)}
            for arm in ("A", "B")}
            for candidate in sorted(candidates)},
    )


def select(validation):
    def key(candidate):
        pairs = validation["comparisons"][candidate]
        full, gate = (pairs[arm]["closed_loop"] for arm in ("A", "B"))
        return (max(0, gate["collision_episodes"] - full["collision_episodes"]),
                max(0, full["safe_goals"] - gate["safe_goals"]),
                gate["p95_total_ms"] / full["p95_total_ms"], VALIDATION[candidate])

    chosen = min(VALIDATION, key=key)
    return dict(threshold=VALIDATION[chosen], validation_candidate=chosen,
                meets_validation_safety=key(chosen)[:2] == (0, 0),
                validation_manifest_sha256=validation["manifest_sha256"],
                model_sha256=file_hash(ARTIFACTS / "model.json"))


def plot(report, output):
    import matplotlib.pyplot as plt

    methods = (("Full MPC", LEARNED, "A", "o"), ("Closest approach 3", REFERENCE, "B", "s"),
               ("Heuristic gate", HEURISTIC, "B", "^"), ("Learned gate", LEARNED, "B", "D"))
    fig, ax = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
    ax.set(title="Adaptive gating on 32 held-out scenes",
           xlabel="Closed-loop p95 latency (ms), mean across scenes",
           ylabel="Safe goal completions (out of 32)")
    for name, candidate, arm, marker in methods:
        row = report["comparisons"][candidate][arm]["closed_loop"]
        p95 = row["p95_total_ms"]
        style = dict(facecolors="none", edgecolors="#486581", s=150) if arm == "A" else dict(s=55)
        ax.scatter(p95, row["safe_goals"], marker=marker, label=f"{name} ({p95:.2f} ms)", **style)
    ax.grid(alpha=0.2)
    ax.legend(loc="best", frameon=False)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "holdout"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=ARTIFACTS / "policy.json")
    args = parser.parse_args()
    report = read_run(args.run, args.stage)
    if args.stage == "validation":
        report["policy"] = select(report)
        args.policy.write_text(json.dumps(report["policy"], indent=2) + "\n", encoding="utf-8")
    else:
        report["policy"] = json.loads(args.policy.read_text(encoding="utf-8"))
        plot(report, args.out)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
