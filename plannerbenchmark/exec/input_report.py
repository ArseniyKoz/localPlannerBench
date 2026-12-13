"""Paired scenario estimates. Timesteps and timing repeats are not independent worlds."""

import csv
from collections import defaultdict

import numpy as np


def fraction(x, n):
    return x / n if n else None


def per_pair(mode, a, b):
    if mode == "closed_loop":
        return {
            "safe_goal_A": float(a["episode_success"]),
            "safe_goal_B": float(b["episode_success"]),
            "safe_goal_delta_B_minus_A": float(b["episode_success"])
            - float(a["episode_success"]),
            "episode_collision_A": float(a["collided_steps"] > 0),
            "episode_collision_B": float(b["collided_steps"] > 0),
            "first_goal_delta_s": b["first_goal_s"] - a["first_goal_s"]
            if a["first_goal_s"] is not None and b["first_goal_s"] is not None
            else None,
            "min_executed_clearance_delta_m": b["min_executed_clearance_lower_m"]
            - a["min_executed_clearance_lower_m"]
            if a["min_executed_clearance_lower_m"] is not None
            and b["min_executed_clearance_lower_m"] is not None
            else None,
            "goal_error_delta_m": b["final_goal_error_m"] - a["final_goal_error_m"],
            "actual_cost_delta_complete": b["trajectory_nominal_cost"]
            - a["trajectory_nominal_cost"]
            if a["trajectory_nominal_cost"] is not None
            and b["trajectory_nominal_cost"] is not None
            else None,
        }
    return {
        "p50_ms_A": a["p50_total_ms"],
        "p50_ms_B": b["p50_total_ms"],
        "p95_ms_A": a["p95_total_ms"],
        "p95_ms_B": b["p95_total_ms"],
        "p95_delta_B_minus_A_ms": b["p95_total_ms"] - a["p95_total_ms"],
        "p50_delta_B_minus_A_ms": b["p50_total_ms"] - a["p50_total_ms"],
        "paired_safe_speedup_A_over_B": b["median_paired_speedup"],
        "paired_safe_cost_delta_B_minus_A": b["mean_paired_cost_delta"],
        "safe_on_time_A": fraction(a["safe_on_time"], a["attempts"]),
        "safe_on_time_B": fraction(b["safe_on_time"], b["attempts"]),
        "unsolved_A": fraction(a["failed"], a["attempts"]),
        "unsolved_B": fraction(b["failed"], b["attempts"]),
        "deadline_miss_A": fraction(a["deadline_misses"], a["attempts"]),
        "deadline_miss_B": fraction(b["deadline_misses"], b["attempts"]),
        "mpc_obstacles_A": a["mean_mpc_obstacles"],
        "mpc_obstacles_B": b["mean_mpc_obstacles"],
    }


def write_comparison(path, rows, seed):
    pairs = defaultdict(dict)
    for row in rows:
        key = tuple(
            row[k]
            for k in (
                "split",
                "candidate",
                "baseline",
                "mode",
                "family",
                "world_obstacles",
                "case",
                "repeat",
            )
        )
        pairs[key][row["arm"]] = row
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (
        split,
        candidate,
        baseline,
        mode,
        family,
        count,
        case,
        _,
    ), pair in pairs.items():
        metrics = per_pair(mode, pair["A"], pair["B"])
        for metric, value in metrics.items():
            for label, n in ((family, count), ("all", "all")):
                # Preserve factorial cells during resampling, even in the overall estimate.
                cell = data[(split, candidate, baseline, mode, label, n, metric)][
                    (family, count)
                ][case]
                if value is not None:
                    cell.append(float(value))
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            (
                "split",
                "candidate",
                "baseline",
                "mode",
                "family",
                "world_obstacles",
                "metric",
                "scenarios",
                "scenarios_with_metric",
                "mean_across_scenarios",
                "ci95_low",
                "ci95_high",
            )
        )
        for key, cells in data.items():
            arrays = [
                np.asarray([np.mean(reps) for reps in cases.values() if reps])
                for cases in cells.values()
            ]
            arrays = [x for x in arrays if len(x)]
            total = sum(len(cases) for cases in cells.values())
            n = sum(map(len, arrays))
            mean = sum(x.sum() for x in arrays) / n if n else None
            lo = hi = None
            if key[0] != "native" and arrays and all(len(x) >= 2 for x in arrays):
                rng = np.random.default_rng(seed)
                draws = (
                    sum(
                        x[rng.integers(len(x), size=(2000, len(x)))].sum(axis=1)
                        for x in arrays
                    )
                    / n
                )
                lo, hi = np.quantile(draws, (0.025, 0.975))
            writer.writerow((*key, total, n, mean, lo, hi))
