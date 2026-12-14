"""Verify an exported A/B run against its source worlds, replay inputs and reported denominators."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from plannerbenchmark.exec.freeze_inputs import load_states
from plannerbenchmark.exec.input_ab import digest, file_hash
from plannerbenchmark.generic.experiment import Experiment
from plannerbenchmark.input_ab import Scene
from plannerbenchmark.input_study import expand_suite, reference_states


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key(row):
    return (
        row["case"],
        row["candidate"],
        row["baseline"],
        row["mode"],
        int(row["repeat"]),
        row["arm"],
    )


def verify_executed_step(scene, k, row, state):
    """Independent distance bound from samples and a bound on relative speed."""
    dt, sub = scene.dt, scene.substeps
    a = np.array([float(row["ax"]), float(row["ay"])])
    q, v = state[:2], state[2:]
    next_state = np.r_[q + dt * v + 0.5 * dt**2 * a, v + dt * a]
    saved = [float(row[col]) for col in ("next_x", "next_y", "next_vx", "next_vy")]
    require(
        np.allclose(saved, next_state, atol=1e-6, rtol=0),
        "Gym/action dynamics mismatch",
    )
    t = np.linspace(0, dt, sub + 1)[:, None]
    relative = (q + t * v + 0.5 * t * t * a)[:, None, :] - scene.centres[
        k * sub : (k + 1) * sub + 1
    ]
    distances = np.linalg.norm(relative, axis=2) - scene.radii - scene.body
    delta_t = dt / sub
    speed_bound = (
        np.linalg.norm(np.diff(relative, axis=0), axis=2) / delta_t
        + (np.linalg.norm(a) + scene.bounds) * delta_t
    )
    independent_lo = np.min(
        np.minimum(distances[:-1], distances[1:]) - speed_bound * delta_t / 2
    )
    independent_hi = distances.min()
    lo, hi = float(row["step_clearance_lower_m"]), float(row["step_clearance_upper_m"])
    require(
        lo <= hi and lo <= independent_hi + 1e-8 and hi >= independent_lo - 1e-8,
        "executed clearance disagrees with full world",
    )
    return saved


def verify_primary_comparisons(path, by_key):
    expected = defaultdict(lambda: defaultdict(list))
    for k, b in by_key.items():
        if k[-1] != "B":
            continue
        a = by_key[k[:-1] + ("A",)]
        if b["mode"] == "replay":
            field = "p95_delta_B_minus_A_ms"
            delta = float(b["p95_total_ms"]) - float(a["p95_total_ms"])
        else:
            field = "safe_goal_delta_B_minus_A"
            delta = int(b["episode_success"] == "True") - int(
                a["episode_success"] == "True"
            )
        for family, n in ((b["family"], b["world_obstacles"]), ("all", "all")):
            group = (
                b["split"],
                b["candidate"],
                b["baseline"],
                b["mode"],
                family,
                n,
                field,
            )
            expected[group][k[0]].append(delta)
    if not expected:
        return 0
    with path.open(encoding="utf-8", newline="") as stream:
        seen = set()
        for row in csv.DictReader(stream):
            g = tuple(
                row[c]
                for c in (
                    "split",
                    "candidate",
                    "baseline",
                    "mode",
                    "family",
                    "world_obstacles",
                    "metric",
                )
            )
            if g not in expected:
                continue
            cases = expected[g]
            avg = np.mean([np.mean(vals) for vals in cases.values()])
            require(
                g not in seen
                and int(row["scenarios_with_metric"]) == len(cases)
                and math.isclose(
                    float(row["mean_across_scenarios"]), avg, abs_tol=1e-8
                ),
                f"{g}: incorrect primary comparison",
            )
            seen.add(g)
    require(seen == set(expected), "missing primary comparison")
    return len(seen)


def verify(directory, suite_path, require_full=False):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    require(
        manifest["state"] == "complete"
        and manifest["protocol"] == "point-mpc-input-ab-v3",
        "incomplete or unsupported run",
    )
    cases = manifest["cases"]
    expected = set(
        itertools.product(
            cases,
            list(manifest["candidates"]) or [""],
            manifest["baselines"],
            manifest["modes"],
            range(1, manifest["repeats"] + 1),
            manifest["arms"],
        )
    )
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as file:
        summary = list(csv.DictReader(file))
    require(
        len(summary) == len(expected) and {key(r) for r in summary} == expected,
        "missing or duplicate summary groups",
    )
    by_key = {key(r): r for r in summary}
    seen = set()
    verified = dict(
        identical_replay_outputs=0,
        cases=len(cases),
        calls=0,
        replay=0,
        executed_steps=0,
        matched_safe_pairs=0,
    )
    with (
        tempfile.TemporaryDirectory(prefix="lb_verify_") as temporary,
        (directory / "calls.csv").open(encoding="utf-8", newline="") as file,
    ):
        suite = expand_suite(suite_path, Path(temporary))
        require(
            set(cases) <= set(suite["cases"]),
            "manifest contains a case outside the suite",
        )
        if require_full:
            require(
                set(cases) == set(suite["cases"])
                and manifest["prefix_steps"] is None
                and manifest["split"] == "all",
                "partial scenario coverage",
            )
        for name, calls in itertools.groupby(csv.DictReader(file), lambda r: r["case"]):
            require(
                name not in seen and name in cases, f"repeated or unknown case {name}"
            )
            seen.add(name)
            spec, meta = suite["cases"][name], cases[name]
            exp = Experiment(spec["experiment"])
            require(
                file_hash(spec["experiment"]) == meta["scene_sha256"]
                and exp.T() == meta["native_steps"],
                f"{name}: wrong scene",
            )
            require(
                0 < meta["steps"] <= exp.T()
                and (not require_full or meta["steps"] == exp.T()),
                f"{name}: truncated case",
            )
            for col in ("origin", "family", "split", "seed"):
                require(spec[col] == meta[col], f"{name}: changed {col}")
            if spec["origin"] == "native":
                tape = load_states(
                    suite["replay_directory"], name, spec["experiment"], exp
                )
                source_hash = file_hash(suite["replay_directory"] / (name + ".csv.gz"))
            else:
                tape = reference_states(exp)
                source_hash = digest(tape)
            require(source_hash == meta["replay_sha256"], f"{name}: wrong replay tape")
            scene = Scene(
                exp,
                SimpleNamespace(**manifest["planner"]),
                spec["obstacle_acceleration_bounds_mps2"],
                meta["steps"],
            )
            require(
                len(scene.ids) == meta["obstacles"], f"{name}: obstacle count mismatch"
            )
            frames, previous, last_position = defaultdict(list), {}, {}
            repeated_inputs = {}
            contacts, unresolved = defaultdict(int), defaultdict(int)
            for row in calls:
                group = key(row)
                require(group in expected, f"{name}: unknown arm or candidate")
                k = int(row["frame"])
                require(
                    k == len(frames[group]) and k < scene.steps,
                    f"{group}: skipped or duplicate frame",
                )
                state = np.array([float(row[c]) for c in ("x", "y", "vx", "vy")])
                require(
                    int(row["world_obstacles"]) == len(scene.ids)
                    and float(row["time_s"]) == k * scene.dt,
                    f"{group}/{k}: wrong world",
                )
                if row["mode"] == "replay":
                    verified["replay"] += 1
                    require(
                        np.array_equal(state, tape[k]),
                        f"{group}/{k}: wrong replay state",
                    )
                else:
                    prior = previous.get(group, np.concatenate(exp.initState()))
                    require(
                        prior is not None
                        and np.allclose(state, prior, rtol=0, atol=1e-9),
                        f"{group}/{k}: broken execution chain",
                    )
                params = scene.params[k : k + scene.horizon + 1]
                require(
                    row["raw_sha256"]
                    == digest([k * scene.dt, scene.dt], state[:2], state[2:], params),
                    f"{group}/{k}: different raw observation",
                )
                if row["outcome"] != "input_error":
                    ids = json.loads(row["selected_ids"])
                    require(
                        len(ids) == int(row["mpc_obstacles"])
                        and len(ids) == len(set(ids))
                        and set(ids) <= set(scene.ids),
                        f"{group}/{k}: bad selected IDs",
                    )
                    if row["arm"] == "A":
                        ref = hashlib.sha256(
                            row["selected_ids"].encode()
                            + params.astype("<f8", copy=False).tobytes()
                        ).hexdigest()
                        require(
                            tuple(ids) == scene.ids and row["input_sha256"] == ref,
                            f"{group}/{k}: control modified its input",
                        )
                elapsed = float(row["total_ms"])
                require(
                    math.isfinite(elapsed)
                    and elapsed >= 0
                    and math.isclose(
                        elapsed + float(row["solver_setup_ms"] or 0),
                        float(row["wall_with_setup_ms"]),
                        abs_tol=1e-6,
                    ),
                    f"{group}/{k}: timing mismatch",
                )
                solved = row["outcome"] == "solved"
                safe = solved and float(row["plan_clearance_lower_m"]) >= 0
                if row["mode"] == "replay" and row["input_sha256"]:
                    policy = row["arm"] == "B" and row["candidate"] in manifest.get("solver_candidates", {})
                    variant = row["candidate"] if policy else None
                    input_key = (row["baseline"], variant, k, row["input_sha256"])
                    status = (
                        row["outcome"],
                        row["acados_status"],
                        row["baseline_outcome"],
                    )
                    values = (
                        tuple(
                            float(row[c])
                            for c in (
                                "ax",
                                "ay",
                                "raw_nominal_cost",
                                "plan_clearance_lower_m",
                            )
                        )
                        if solved
                        else ()
                    )
                    if input_key in repeated_inputs:
                        old_status, old_values = repeated_inputs[input_key]
                        require(
                            old_status == status
                            and np.allclose(old_values, values, atol=1e-9, rtol=1e-9),
                            f"{name}/{k}/{row['baseline']}: identical prepared input produced different solver outputs",
                        )
                        verified["identical_replay_outputs"] += 1
                    else:
                        repeated_inputs[input_key] = status, values
                if row["mode"] == "closed_loop":
                    previous[group] = (
                        verify_executed_step(scene, k, row, state) if solved else None
                    )
                    verified["executed_steps"] += int(solved)
                    last_position[group] = previous[group][:2] if solved else state[:2]
                    if solved:
                        upper, lower = (
                            float(row["step_clearance_upper_m"]),
                            float(row["step_clearance_lower_m"]),
                        )
                        contacts[group] += int(upper < 0)
                        unresolved[group] += int(lower < 0 <= upper)
                frames[group].append((elapsed, solved, safe))
                verified["calls"] += 1
            require(
                set(frames) == {g for g in expected if g[0] == name},
                f"{name}: missing calls",
            )
            for g, items in frames.items():
                s = by_key[g]
                require(
                    len(items) == int(s["attempts"])
                    and sum(x[1] for x in items) == int(s["solved"])
                    and sum(x[2] for x in items) == int(s["safe_plans"]),
                    f"{g}: incorrect denominators",
                )
                require(
                    math.isclose(
                        float(s["p95_total_ms"]),
                        np.percentile([x[0] for x in items], 95),
                        abs_tol=1e-7,
                    ),
                    f"{g}: wrong p95",
                )
                if g[3] == "replay":
                    require(len(items) == scene.steps, f"{g}: incomplete replay")
                    if g[-1] == "B":
                        ratios = [
                            a[0] / b[0]
                            for a, b in zip(frames[g[:-1] + ("A",)], items)
                            if a[2] and b[2] and min(a[0], b[0]) > 0
                        ]
                        require(
                            len(ratios) == int(s["paired_safe_calls"]),
                            f"{g}: wrong paired denominator",
                        )
                        require(
                            math.isclose(
                                np.median(ratios),
                                float(s["median_paired_speedup"]),
                                abs_tol=1e-8,
                            )
                            if ratios
                            else not s["median_paired_speedup"],
                            f"{g}: wrong paired speedup",
                        )
                        verified["matched_safe_pairs"] += len(ratios)
                else:
                    executed = sum(x[1] for x in items)
                    goal_error = np.linalg.norm(
                        last_position[g] - scene.params[executed, 2:4]
                    )
                    require(
                        math.isclose(
                            float(s["final_goal_error_m"]), goal_error, abs_tol=1e-8
                        ),
                        f"{g}: incorrect final distance",
                    )
                    if len(items) < scene.steps:
                        require(
                            not items[-1][1]
                            or s["episode_outcome"] == "environment_terminated",
                            f"{g}: truncated episode",
                        )
                    success = (
                        sum(x[1] for x in items) == scene.steps
                        and contacts[g] == 0
                        and unresolved[g] == 0
                        and float(s["final_goal_error_m"]) < meta["goal_tolerance_m"]
                    )
                    require(
                        contacts[g] == int(s["collided_steps"])
                        and (s["episode_success"] == "True") == success,
                        f"{g}: incorrect navigation outcome",
                    )
    require(seen == set(cases), "missing scenes in call log")
    verified["primary_comparisons"] = verify_primary_comparisons(
        directory / "comparison.csv", by_key
    )
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("examples/point_robot/moving_obstacles/study.yaml"),
    )
    parser.add_argument(
        "--require-full",
        action="store_true",
        help="also require every scene at full duration",
    )
    opts = parser.parse_args()
    try:
        print(
            json.dumps(verify(opts.directory, opts.suite, opts.require_full), indent=2)
        )
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
