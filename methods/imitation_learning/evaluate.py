"""Summarize verified benchmark logs and render presentation figures."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from methods.imitation_learning.features import probabilities


MLP = "inputs/imitation_learning.py:prepare"
METHODS = {
    "Full MPC": (MLP, "A"),
    "Nearest 3": ("inputs/nearest_three.py:prepare", "B"),
    "Closest approach 3": ("inputs/closest_approach_three.py:prepare", "B"),
    "MLP": (MLP, "B"),
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def rate_of_changes(calls):
    previous = {}
    changes = transitions = 0
    for row in calls:
        current = row["selected_ids"]
        if not current:
            continue
        key = (row["case"], row["repeat"])
        last = previous.get(key)
        if last is not None and int(row["frame"]) == last[0] + 1:
            transitions += 1
            changes += current != last[1]
        previous[key] = (int(row["frame"]), current)
    return dict(changes=changes, transitions=transitions)


def summarize(summaries, calls, pairs, cases):
    results = {}
    for name, (candidate, arm) in METHODS.items():
        if candidate not in pairs:
            continue
        method = {}
        for mode in ("replay", "closed_loop"):
            rows = [
                r
                for r in summaries
                if r["case"] in cases
                and r["mode"] == mode
                and r["candidate"] == candidate
                and r["arm"] == arm
            ]
            selected_calls = [
                r
                for r in calls
                if r["case"] in cases
                and r["mode"] == mode
                and r["candidate"] == candidate
                and r["arm"] == arm
            ]
            if not rows:
                continue
            item = {
                key: float(np.mean([float(r[key]) for r in rows]))
                for key in (
                    "p50_total_ms",
                    "p95_total_ms",
                    "mean_input_ms",
                    "mean_mpc_call_ms",
                    "mean_mpc_obstacles",
                )
            }
            world = float(np.mean([int(r["world_obstacles"]) for r in rows]))
            item["obstacle_reduction"] = 1 - item["mean_mpc_obstacles"] / world
            item.update(
                {
                    key: sum(int(r[key]) for r in rows)
                    for key in (
                        "attempts",
                        "failed",
                        "deadline_misses",
                        "safe_plans",
                        "plan_collisions",
                    )
                }
            )
            item["setup_ms"] = sum(float(r["solver_setup_ms"]) for r in rows)
            item["selection_changes"] = rate_of_changes(selected_calls)
            if mode == "closed_loop":
                item.update(
                    episodes=len(rows),
                    safe_goals=sum(r["episode_success"] == "True" for r in rows),
                    collision_episodes=sum(int(r["collided_steps"]) > 0 for r in rows),
                    min_executed_clearance_lower_m=min(
                        float(r["min_executed_clearance_lower_m"])
                        for r in rows
                        if r["min_executed_clearance_lower_m"]
                    ),
                    mean_final_goal_error_m=float(
                        np.mean([float(r["final_goal_error_m"]) for r in rows])
                    ),
                )
            method[mode] = item
        results[name] = method
    return results


def inference_timings(dataset, weights):
    # Separate measurement on replay feature batches. Benchmark input_ms also includes
    # feature extraction, building the selected input and the benchmark's validation.
    with np.load(dataset, allow_pickle=False) as data, np.load(
        weights, allow_pickle=False
    ) as model:
        features, scene, frame = (data[key] for key in ("features", "scene", "frame"))
        means, scales = model["mean"], model["scale"]
        layers = tuple((model[f"w{i}"], model[f"b{i}"]) for i in range(3))
    splits = np.flatnonzero((scene[1:] != scene[:-1]) | (frame[1:] != frame[:-1])) + 1
    batches = np.split(features, splits)
    probabilities(batches[0], means, scales, layers)
    times = []
    for batch in batches:
        start = perf_counter_ns()
        probabilities(batch, means, scales, layers)
        times.append((perf_counter_ns() - start) / 1000)
    return dict(
        batches=len(times),
        p50_us=float(np.median(times)),
        p95_us=float(np.percentile(times, 95)),
    )


def figures(results, output):
    import matplotlib.pyplot as plt

    names = list(results)
    colors = ["#486581", "#849ca9", "#ba793d", "#167565"]
    modes = ("replay", "closed_loop")
    max_p95 = max(results[name][mode]["p95_total_ms"] for name in names for mode in modes)
    min_safe_goals = min(results[name]["closed_loop"]["safe_goals"] for name in names)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.8, 4.3), layout="constrained")
    fig.suptitle("Planning latency and safe goal completion")
    for ax, title, mode in zip(axes, ("Replay", "Closed-loop"), modes):
        for name, color in zip(names, colors):
            ax.scatter(
                results[name][mode]["p95_total_ms"],
                results[name]["closed_loop"]["safe_goals"],
                s=85,
                color=color,
                label=name,
            )
        ax.set(
            title=title,
            xlabel="p95 latency (ms), mean across scenes",
            xlim=(0, 1.12 * max_p95),
            ylim=(max(0, min_safe_goals - 3), 33),
        )
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Closed-loop safe goals (32 scenes)")
    axes[0].legend(loc="lower right", frameon=False)
    fig.savefig(output / "latency_safety.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.1, 4.0), layout="constrained")
    ax.barh(
        names,
        [results[name]["replay"]["mean_mpc_obstacles"] for name in names],
        color=colors,
    )
    ax.bar_label(ax.containers[0], fmt="%.2f", padding=4)
    ax.invert_yaxis()
    ax.set(
        title="Obstacle inputs passed to MPC",
        xlabel="Obstacles per replay call, mean across scenes",
        xlim=(0, 10.1),
    )
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(output / "selected_obstacles.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["state"] != "complete" or manifest["split"] != "dev":
        raise ValueError("a completed development benchmark is required")
    training = json.loads(args.training.read_text(encoding="utf-8"))
    for path, key in (
        (args.dataset, "dataset_sha256"),
        (args.weights, "weights_sha256"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != training[key]:
            raise ValueError(f"{path} differs from the artifact in the training report")
    validation = training["validation"]["scenes"]
    pairs = manifest["candidates"]
    summaries, calls = (
        read_csv(args.run / name) for name in ("summary.csv", "calls.csv")
    )
    overall = summarize(summaries, calls, pairs, manifest["cases"])
    held_out = summarize(summaries, calls, pairs, validation)
    comparison = read_csv(args.run / "comparison.csv")
    bounds = defaultdict(dict)
    for row in comparison:
        if (
            row["family"] == "all"
            and row["candidate"] in pairs
            and row["mean_across_scenarios"]
        ):
            bounds[row["candidate"]][row["metric"]] = {
                key: float(row[key]) if row[key] else None
                for key in ("mean_across_scenarios", "ci95_low", "ci95_high")
            }
    args.out.mkdir(parents=True, exist_ok=True)
    data = dict(
        overall=overall,
        validation=held_out,
        paired=bounds,
        weights_sha256=training["weights_sha256"],
        model_forward=inference_timings(args.dataset, args.weights),
        environment={
            key: manifest[key]
            for key in (
                "revision",
                "acados_revision",
                "python",
                "packages",
                "machine",
                "cpu_affinity",
                "threads",
                "elapsed_seconds",
                "acados_builds",
            )
        },
    )
    (args.out / "metrics.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )
    if set(overall) == set(METHODS) and len(manifest["cases"]) == 32:
        figures(overall, args.out)


if __name__ == "__main__":
    main()
