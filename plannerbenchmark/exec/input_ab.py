"""Compare input preparation functions with one generated, unchanged point-mass MPC."""

import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import yaml

from plannerbenchmark.input_ab import (
    Scene,
    common_objective,
    identity,
    load_preparer,
    prepare,
)
from plannerbenchmark.exec.freeze_inputs import load_states


FIELDS = (
    "case",
    "mode",
    "repeat",
    "frame",
    "time_s",
    "arm",
    "x",
    "y",
    "vx",
    "vy",
    "raw_sha256",
    "input_sha256",
    "outcome",
    "acados_status",
    "error",
    "input_ms",
    "mpc_call_ms",
    "total_ms",
    "ax",
    "ay",
    "raw_nominal_cost",
    "plan_clearance_lower_m",
    "plan_clearance_upper_m",
    "step_clearance_lower_m",
    "step_clearance_upper_m",
    "first_stage_cost",
    "next_terminal_cost",
    "next_x",
    "next_y",
    "next_vx",
    "next_vy",
)


def digest(*values):
    h = hashlib.sha256()
    for value in values:
        h.update(np.asarray(value, dtype="<f8").tobytes())
    return h.hexdigest()


def call(planner, scene, objective, k, obs, preparer, arm, mode, rep):
    row = dict(
        mode=mode,
        repeat=rep,
        frame=k,
        time_s=obs.time_s,
        arm=arm,
        x=obs.position[0],
        y=obs.position[1],
        vx=obs.velocity[0],
        vy=obs.velocity[1],
        raw_sha256=digest(
            [obs.time_s, obs.dt], obs.position, obs.velocity, obs.parameters
        ),
    )
    start = perf_counter_ns()
    try:
        inputs = prepare(preparer, obs)
    except Exception as exc:
        elapsed = (perf_counter_ns() - start) / 1e6
        row.update(
            outcome="input_error",
            error=f"{type(exc).__name__}: {exc}",
            input_ms=elapsed,
            total_ms=elapsed,
        )
        return row
    ready = perf_counter_ns()
    try:
        action = planner.computeAction(
            obs.position, obs.velocity, stage_parameters=inputs
        )
        row["acados_status"] = planner.last_status
        plan = planner.control_plan()
    except Exception as exc:
        row.update(outcome="solver_error", error=f"{type(exc).__name__}: {exc}")
        plan = None
    end = perf_counter_ns()
    row.update(
        input_ms=(ready - start) / 1e6,
        mpc_call_ms=(end - ready) / 1e6,
        total_ms=(end - start) / 1e6,
        input_sha256=digest(inputs),
    )
    if plan is None:
        row.setdefault("outcome", "solver_failed")
        return row  # a reused action from a failed upstream solve is not accepted
    if (
        row["acados_status"] != 0
        or not np.array_equal(action, plan[0])
        or not np.isfinite(plan).all()
    ):
        row.update(
            outcome="invalid_plan", error="invalid MPC status, control or returned plan"
        )
        return row
    try:
        quality = scene.evaluate(k, obs.position, obs.velocity, plan, objective)
    except (ValueError, ArithmeticError) as exc:
        row.update(outcome="invalid_plan", error=str(exc))
        return row
    row.update(quality, outcome="solved", ax=float(action[0]), ay=float(action[1]))
    return row


def closed_loop(exp, planner, scene, objective, preparer, arm, rep):
    env = exp.env(render=False)
    rows = []
    outcome = "complete"
    goal_tolerance = float(exp.primeGoal().epsilon())
    planner.reset_for_comparison()
    try:
        state = env.reset(pos=exp.initState()[0], vel=exp.initState()[1])
        exp.addScene(env)
        for k in range(scene.steps):
            obs = scene.observation(k, state["x"], state["xdot"])
            row = call(
                planner, scene, objective, k, obs, preparer, arm, "closed_loop", rep
            )
            rows.append(row)
            if row["outcome"] != "solved":
                outcome = row["outcome"]
                break
            action = np.array([row["ax"], row["ay"]])
            state, _, done, _ = env.step(action)
            row.update(
                next_x=state["x"][0],
                next_y=state["x"][1],
                next_vx=state["xdot"][0],
                next_vy=state["xdot"][1],
            )
            expected = (
                obs.position + scene.dt * obs.velocity + 0.5 * scene.dt**2 * action
            )
            if not np.allclose(state["x"], expected, atol=1e-6, rtol=0.0):
                raise ValueError(
                    "simulator step differs from the scored double-integrator trajectory"
                )
            if done and k + 1 < scene.steps:
                outcome = "environment_terminated"
                break
        goal_error = float(np.linalg.norm(state["x"] - scene.params[scene.steps, 2:4]))
        if outcome == "complete":
            if any(r["step_clearance_upper_m"] < 0 for r in rows):
                outcome = "collision"
            elif any(r["step_clearance_lower_m"] < 0 for r in rows):
                outcome = "clearance_unresolved"
            elif goal_error >= goal_tolerance:
                outcome = "goal_missed"
    finally:
        env.close()
    return rows, outcome, goal_error


def safe_plan(row):
    return row["outcome"] == "solved" and row["plan_clearance_lower_m"] >= 0


def summary(rows, case, mode, arm, rep, steps, paired=(), outcome="", goal_error=None):
    solved = [r for r in rows if r["outcome"] == "solved"]
    times = [r["total_ms"] for r in rows]
    mpc_times = [r["mpc_call_ms"] for r in rows if "mpc_call_ms" in r]
    executed = solved if mode == "closed_loop" else []
    return dict(
        case=case,
        mode=mode,
        repeat=rep,
        arm=arm,
        scheduled_scene_steps=steps,
        attempts=len(rows),
        solved=len(solved),
        safe_plans=sum(map(safe_plan, solved)),
        failed=len(rows) - len(solved),
        input_errors=sum(r["outcome"] == "input_error" for r in rows),
        mpc_calls=len(mpc_times),
        mean_input_ms=float(np.mean([r["input_ms"] for r in rows])) if rows else None,
        mean_mpc_call_ms=float(np.mean(mpc_times)) if mpc_times else None,
        plan_collisions=sum(r["plan_clearance_upper_m"] < 0 for r in solved),
        unresolved_plans=sum(
            r["plan_clearance_lower_m"] < 0 <= r["plan_clearance_upper_m"]
            for r in solved
        ),
        p50_total_ms=float(np.median(times)) if times else None,
        p95_total_ms=float(np.percentile(times, 95)) if times else None,
        paired_safe_calls=len(paired) if mode == "replay" else None,
        median_paired_speedup=float(
            np.median([a["total_ms"] / b["total_ms"] for a, b in paired])
        )
        if paired
        else None,
        mean_paired_cost_delta=float(
            np.mean([b["raw_nominal_cost"] - a["raw_nominal_cost"] for a, b in paired])
        )
        if paired
        else None,
        executed_steps=len(solved) if mode == "closed_loop" else None,
        episode_outcome=outcome,
        episode_success=outcome == "complete" if mode == "closed_loop" else None,
        collided_steps=sum(r["step_clearance_upper_m"] < 0 for r in executed)
        if mode == "closed_loop"
        else None,
        executed_path_m=sum(
            np.hypot(r["next_x"] - r["x"], r["next_y"] - r["y"]) for r in executed
        )
        if executed
        else None,
        trajectory_nominal_cost=(
            sum(r["first_stage_cost"] for r in executed)
            + executed[-1]["next_terminal_cost"]
            if len(executed) == steps
            else None
        ),
        final_goal_error_m=goal_error,
        min_executed_clearance_lower_m=min(
            (r["step_clearance_lower_m"] for r in solved), default=None
        )
        if mode == "closed_loop"
        else None,
        min_executed_clearance_upper_m=min(
            (r["step_clearance_upper_m"] for r in solved), default=None
        )
        if mode == "closed_loop"
        else None,
    )


def run_case(
    name, config, exp, planner, candidate, steps, repeats, seed, writer, states
):
    case_seed = int.from_bytes(
        hashlib.sha256(f"{seed}/{name}".encode()).digest()[:8], "big"
    )
    scene = Scene(
        exp,
        planner.config,
        config["obstacle_acceleration_bounds_mps2"],
        steps,
        case_seed,
    )
    objective = common_objective(exp, planner.config)
    functions = {"A": identity, "B": candidate}
    summaries = []
    for rep in range(1, repeats + 1):
        order = ("A", "B") if rep % 2 else ("B", "A")
        for arm in order:
            rows, outcome, goal_error = closed_loop(
                exp, planner, scene, objective, functions[arm], arm, rep
            )
            writer.writerows(dict(r, case=name) for r in rows)
            summaries.append(
                summary(
                    rows,
                    name,
                    "closed_loop",
                    arm,
                    rep,
                    steps,
                    outcome=outcome,
                    goal_error=goal_error,
                )
            )
        replay = {"A": [], "B": []}
        for k, state in enumerate(states[:steps]):
            obs = scene.observation(k, state[:2], state[2:])
            for arm in order if k % 2 == 0 else order[::-1]:
                planner.reset_for_comparison()  # identical cold start on this fixed replay input
                row = call(
                    planner,
                    scene,
                    objective,
                    k,
                    obs,
                    functions[arm],
                    arm,
                    "replay",
                    rep,
                )
                replay[arm].append(row)
                writer.writerow(dict(row, case=name))
        pairs = [
            (a, b)
            for a, b in zip(replay["A"], replay["B"])
            if safe_plan(a) and safe_plan(b)
        ]
        for arm in ("A", "B"):
            paired = pairs if arm == "B" else [(a, a) for a, _ in pairs]
            summaries.append(
                summary(replay[arm], name, "replay", arm, rep, steps, paired=paired)
            )
    return summaries


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    from plannerbenchmark.generic.experiment import Experiment
    from plannerbenchmark.planner.acadosMpcPlanner import AcadosMpcPlanner

    suite = yaml.safe_load(args.suite.read_text(encoding="utf-8"))
    names = args.case or list(suite["cases"])
    if len(set(names)) != len(names) or set(names) - suite["cases"].keys():
        raise ValueError("case names must be distinct entries in the suite")
    if args.repeat < 1 or args.steps is not None and args.steps < 1:
        raise ValueError("repeat and steps must be positive")
    candidate = load_preparer(args.candidate)
    root = args.suite.resolve().parent
    planner_path = root / suite["planner"]
    settings = yaml.safe_load(planner_path.read_text(encoding="utf-8"))
    if settings.get("name") != "AcadosMpc":
        raise ValueError(
            "this protocol expects one AcadosMpc point-robot configuration"
        )
    paths = {name: root / suite["cases"][name]["experiment"] for name in names}
    experiments = {name: Experiment(path) for name, path in paths.items()}
    replay_dir = root / suite["replay_directory"]
    states = {
        name: load_states(replay_dir, name, paths[name], exp)
        for name, exp in experiments.items()
    }
    if args.steps is not None and any(args.steps > e.T() for e in experiments.values()):
        raise ValueError("--steps exceeds a selected native scene duration")
    try:
        candidate_source = inspect.getsourcefile(candidate)
    except TypeError:
        candidate_source = None
    repo = Path(__file__).resolve().parents[2]
    revision = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, capture_output=True
    )
    dirty = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        text=True,
        capture_output=True,
    )
    acados = os.environ.get("ACADOS_SOURCE_DIR")
    backend_revision = (
        subprocess.run(
            ["git", "-C", acados, "rev-parse", "HEAD"], text=True, capture_output=True
        )
        if acados
        else None
    )
    manifest = dict(
        state="running",
        protocol="point-mpc-input-ab-v1",
        candidate=args.candidate,
        candidate_sha256=file_hash(candidate_source) if candidate_source else None,
        revision=revision.stdout.strip() or None,
        git_dirty=bool(dirty.stdout) if dirty.returncode == 0 else None,
        acados_revision=backend_revision.stdout.strip()
        if backend_revision and backend_revision.returncode == 0
        else None,
        suite_sha256=file_hash(args.suite),
        scene_source_revision=suite.get("source_revision"),
        replay_generation_sha256=file_hash(replay_dir / "generation.json"),
        planner_sha256=file_hash(planner_path),
        planner=settings,
        repeats=args.repeat,
        seed=args.seed,
        python=platform.python_version(),
        machine=platform.platform(),
        cpu=platform.processor(),
        packages={
            n: importlib.metadata.version(n)
            for n in ("numpy", "casadi", "acados_template", "planarenvs", "gym")
        },
        cases={
            n: dict(
                scene_sha256=file_hash(paths[n]),
                replay_sha256=file_hash(replay_dir / (n + ".csv.gz")),
                source_path=suite["cases"][n].get("source_path"),
                native_steps=e.T(),
                steps=args.steps or e.T(),
                dt=e.dt(),
                obstacles=len(e.obstacles()),
                goal_tolerance_m=float(e.primeGoal().epsilon()),
            )
            for n, e in experiments.items()
        },
    )
    args.out.mkdir(parents=True, exist_ok=False)

    def save():
        part = args.out / "manifest.tmp"
        part.write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        part.replace(args.out / "manifest.json")

    save()
    summaries = []
    try:
        with (args.out / "calls.csv").open("x", encoding="utf-8", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=FIELDS)
            writer.writeheader()
            for name, exp in experiments.items():
                with tempfile.TemporaryDirectory(prefix="input_ab_") as build:
                    planner = AcadosMpcPlanner(exp, build_directory=build, **settings)
                    try:
                        summaries.extend(
                            run_case(
                                name,
                                suite["cases"][name],
                                exp,
                                planner,
                                candidate,
                                args.steps or exp.T(),
                                args.repeat,
                                args.seed,
                                writer,
                                states[name],
                            )
                        )
                    finally:
                        del planner
                log.flush()
        with (args.out / "summary.csv").open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=summaries[0])
            writer.writeheader()
            writer.writerows(summaries)
        manifest["state"] = "complete"
    except BaseException as exc:
        manifest.update(
            state="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        save()
    for s in summaries:
        detail = s["episode_outcome"]
        if s["mode"] == "replay" and s["arm"] == "B":
            speed = s["median_paired_speedup"]
            detail = (
                f"{s['paired_safe_calls']} jointly safe pairs, A/B {speed:.3f}x"
                if speed is not None
                else "0 jointly safe pairs"
            )
        print(
            f"{s['case']} {s['mode']} {s['arm']}: {s['solved']}/{s['attempts']} solves, "
            f"p95 {s['p95_total_ms']:.3f} ms  {detail}"
        )
    print(f"Results: {args.out.resolve()}")
    return int(any(s["input_errors"] for s in summaries))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("examples/point_robot/moving_obstacles/suite.yaml"),
    )
    parser.add_argument(
        "--candidate",
        default="inputs/hold_positions.py:prepare",
        help="module:callable or file.py:callable, called immediately before the same MPC",
    )
    parser.add_argument(
        "--case",
        action="append",
        help="case ID (repeatable); default is the full suite",
    )
    parser.add_argument(
        "--steps",
        type=int,
        help="explicit prefix for smoke testing; default is every native step",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="deterministic per-case/frame seed exposed to both preparers",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new directory for manifest and CSV results",
    )
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
