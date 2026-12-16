"""Compare input preparation functions under the same selected point-robot MPC."""

import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import random
import shutil
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import yaml

from plannerbenchmark.input_ab import (
    Scene,
    common_objective,
    identity,
    load_preparer,
    prepared_input,
)
from plannerbenchmark.exec.freeze_inputs import load_states
from plannerbenchmark.fixed_normal import BASELINES, EXTRA_METHOD, SOURCE_REVISION
from plannerbenchmark.input_study import expand_suite, reference_states


FIELDS = (
    "case",
    "candidate",
    "baseline",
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
    "world_obstacles",
    "mpc_obstacles",
    "selected_ids",
    "initially_overlapping",
    "outcome",
    "acados_status",
    "sqp",
    "solve_ms",
    "choice",
    "baseline_status",
    "baseline_outcome",
    "conic_U",
    "conic_L",
    "conic_gap",
    "conic_first_gap_ms",
    "conic_checker_ms",
    "conic_miss_between_nodes",
    "common_qps",
    "common_socps",
    "verification_qps",
    "max_exact_pairs",
    "error",
    "input_ms",
    "mpc_call_ms",
    "total_ms",
    "solver_setup_ms",
    "wall_with_setup_ms",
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
    "goal_error_after_m",
)


def digest(*values):
    h = hashlib.sha256()
    for value in values:
        h.update(np.asarray(value, dtype="<f8").tobytes())
    return h.hexdigest()


def call(planner, scene, objective, k, obs, preparer, arm, mode, rep):
    row = dict(
        baseline=getattr(planner, "baseline", "acados"),
        mode=mode,
        repeat=rep,
        frame=k,
        time_s=obs.time_s,
        arm=arm,
        x=obs.position[0],
        y=obs.position[1],
        vx=obs.velocity[0],
        vy=obs.velocity[1],
        world_obstacles=len(obs.obstacle_ids),
        initially_overlapping=bool(
            np.any(
                np.linalg.norm(
                    obs.parameters[0, 4:-1].reshape(-1, 3)[:, :2] - obs.position, axis=1
                )
                < obs.parameters[0, 6:-1:3] + obs.parameters[0, -1]
            )
        ),
        raw_sha256=digest(
            [obs.time_s, obs.dt], obs.position, obs.velocity, obs.parameters
        ),
    )
    start = perf_counter_ns()
    try:
        submission = prepared_input(preparer, obs)
        inputs = submission.parameters
        solver_obs = replace(obs, obstacle_ids=submission.obstacle_ids)
        row["mpc_obstacles"] = len(submission.obstacle_ids)
        if hasattr(planner, "validate_input"):
            planner.validate_input(solver_obs, inputs)
    except Exception as exc:
        elapsed = (perf_counter_ns() - start) / 1e6
        row.update(
            outcome="input_error",
            error=f"{type(exc).__name__}: {exc}",
            input_ms=elapsed,
            total_ms=elapsed,
            wall_with_setup_ms=elapsed,
        )
        return row
    ready = perf_counter_ns()
    try:
        if hasattr(planner, "solve_prepared"):
            action, plan, diagnostics = planner.solve_prepared(solver_obs, inputs)
            row.update(diagnostics)
        else:
            action = planner.computeAction(
                obs.position, obs.velocity, stage_parameters=inputs
            )
            row["acados_status"] = planner.last_status
            plan = planner.control_plan() if planner.last_status == 0 else None
    except Exception as exc:
        from plannerbenchmark.exec.acados_inputs import SolverBuildError

        if isinstance(exc, SolverBuildError):
            raise
        row.update(outcome="solver_error", error=f"{type(exc).__name__}: {exc}")
        plan = None
    end = perf_counter_ns()
    setup_ms = row.get("solver_setup_ms", 0.0)
    row["selected_ids"] = json.dumps(submission.obstacle_ids, separators=(",", ":"))
    row.update(
        input_ms=(ready - start) / 1e6,
        mpc_call_ms=(end - ready) / 1e6 - setup_ms,
        total_ms=(end - start) / 1e6 - setup_ms,
        solver_setup_ms=setup_ms,
        wall_with_setup_ms=(end - start) / 1e6,
        input_sha256=hashlib.sha256(
            row["selected_ids"].encode() + inputs.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
    )
    if plan is None:
        status = row.get("baseline_outcome", "solver_failed")
        row.setdefault("outcome", "solver_error" if status == "error" else status)
        return row  # a reused action from a failed upstream solve is not accepted
    if not np.array_equal(action, plan[0]) or not np.isfinite(plan).all():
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
    executed_steps = 0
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
            executed_steps += 1
            row.update(
                next_x=state["x"][0],
                next_y=state["x"][1],
                next_vx=state["xdot"][0],
                next_vy=state["xdot"][1],
                goal_error_after_m=float(
                    np.linalg.norm(state["x"] - scene.params[k + 1, 2:4])
                ),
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
        goal_error = float(
            np.linalg.norm(state["x"] - scene.params[executed_steps, 2:4])
        )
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


def summary(
    rows,
    case,
    mode,
    arm,
    rep,
    steps,
    paired=(),
    outcome="",
    goal_error=None,
    dt=None,
    goal_tol=None,
):
    solved = [r for r in rows if r["outcome"] == "solved"]
    times = [r["total_ms"] for r in rows]
    mpc_times = [r["mpc_call_ms"] for r in rows if "mpc_call_ms" in r]
    executed = solved if mode == "closed_loop" else []
    checked = [r for r in rows if "baseline_outcome" in r]
    return dict(
        case=case,
        baseline=rows[0].get("baseline", "acados") if rows else None,
        mode=mode,
        repeat=rep,
        arm=arm,
        scheduled_scene_steps=steps,
        attempts=len(rows),
        world_obstacles=rows[0].get("world_obstacles") if rows else None,
        mean_mpc_obstacles=float(
            np.mean([r["mpc_obstacles"] for r in rows if "mpc_obstacles" in r])
        )
        if any("mpc_obstacles" in r for r in rows)
        else None,
        solver_setup_ms=sum(r.get("solver_setup_ms", 0.0) for r in rows),
        initially_overlapping=sum(r.get("initially_overlapping", False) for r in rows),
        deadline_ms=1000 * dt if dt else None,
        deadline_misses=sum(t > 1000 * dt for t in times) if dt else None,
        safe_on_time=sum(safe_plan(r) and r["total_ms"] <= 1000 * dt for r in rows)
        if dt
        else None,
        first_goal_s=next(
            (r["time_s"] + dt for r in executed if r["goal_error_after_m"] < goal_tol),
            None,
        )
        if dt and goal_tol
        else None,
        solved=len(solved),
        safe_plans=sum(map(safe_plan, solved)),
        failed=len(rows) - len(solved),
        conic_reports=len(checked),
        **{
            key: sum(r[key] for r in checked) if checked else None
            for key in ("common_qps", "common_socps", "verification_qps")
        },
        baseline_certified_gaps=sum(
            r["baseline_outcome"] == "certified_gap" for r in checked
        )
        if checked
        else None,
        solver_errors=sum(r["outcome"] == "solver_error" for r in rows),
        invalid_plans=sum(r["outcome"] == "invalid_plan" for r in rows),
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


def compare_to_full_soc(reference, rows):
    """Match the *same* processed input and two safe plans before taking timing ratios."""
    result = dict(
        vs_full_soc_same_inputs=None,
        vs_full_soc_safe_pairs=None,
        false_infeasible_vs_full_soc=None,
        median_speedup_vs_full_soc=None,
        mean_cost_delta_vs_full_soc=None,
    )
    if reference is None:
        return result
    if len(reference) != len(rows):
        raise ValueError("incomplete replay comparison")
    matched = 0
    false_infeasible = 0
    ratios, costs = [], []
    for ref, row in zip(reference, rows):
        if ref["frame"] != row["frame"] or ref["raw_sha256"] != row["raw_sha256"]:
            raise ValueError("unmatched replay input")
        if ref.get("input_sha256") is None or ref["input_sha256"] != row.get(
            "input_sha256"
        ):
            continue
        matched += 1
        if (
            row.get("baseline_outcome") == "reported_infeasible"
            and ref["outcome"] == "solved"
            and ref.get("conic_U") is not None
        ):
            false_infeasible += 1
        if (
            safe_plan(ref)
            and safe_plan(row)
            and min(ref["total_ms"], row["total_ms"]) > 0
        ):
            ratios.append(ref["total_ms"] / row["total_ms"])
            costs.append(row["raw_nominal_cost"] - ref["raw_nominal_cost"])
    result.update(
        vs_full_soc_same_inputs=matched,
        false_infeasible_vs_full_soc=false_infeasible,
        vs_full_soc_safe_pairs=len(ratios),
        median_speedup_vs_full_soc=float(np.median(ratios)) if ratios else None,
        mean_cost_delta_vs_full_soc=float(np.mean(costs)) if costs else None,
    )
    return result


def check_replay_output(row, seen):
    """Identical numerical inputs in a reset, deterministic solver must agree."""
    if "input_sha256" not in row:
        return
    key = (row["baseline"], row["frame"], row["raw_sha256"], row["input_sha256"])
    status = (row["outcome"], row.get("acados_status"), row.get("baseline_outcome"))
    values = (
        tuple(
            row[k] for k in ("ax", "ay", "raw_nominal_cost", "plan_clearance_lower_m")
        )
        if row["outcome"] == "solved"
        else ()
    )
    prev_status, prev_values = seen.setdefault(key, (status, values))
    if status != prev_status or (
        values != prev_values
        and not np.allclose(values, prev_values, rtol=1e-9, atol=1e-9)
    ):
        raise ValueError(
            f"{row['baseline']} frame {row['frame']}: identical prepared input produced different solver outputs"
        )


def run_case(
    name,
    config,
    exp,
    planners,
    candidate,
    steps,
    repeats,
    seed,
    writer,
    states,
    modes,
    candidate_name=None,
    seen_inputs=None,
    candidate_planner=None,
):
    if seen_inputs is None:
        seen_inputs = {}
    case_seed = int.from_bytes(
        hashlib.sha256(f"{seed}/{name}".encode()).digest()[:8], "big"
    )
    def select_planner(baseline, arm):
        if arm == "B" and candidate_planner is not None:
            return candidate_planner
        return planners[baseline]

    settings = next(iter(planners.values())).config
    scene = Scene(
        exp, settings, config["obstacle_acceleration_bounds_mps2"], steps, case_seed
    )
    objective = common_objective(exp, settings)
    preparers = (
        {"A": identity} if candidate is None else {"A": identity, "B": candidate}
    )
    summaries = []
    for rep in range(1, repeats + 1):
        order = (
            tuple(preparers) if (case_seed + rep) % 2 else tuple(reversed(preparers))
        )
        baseline_order = list(planners)
        rng = random.Random(case_seed + rep)
        rng.shuffle(baseline_order)
        if "closed_loop" in modes:
            for baseline in baseline_order:
                for arm in order:
                    rows, outcome, goal_error = closed_loop(
                        exp,
                        select_planner(baseline, arm),
                        scene,
                        objective,
                        preparers[arm],
                        arm,
                        rep,
                    )
                    writer.writerows(
                        dict(r, case=name, candidate=candidate_name) for r in rows
                    )
                    item = summary(
                        rows,
                        name,
                        "closed_loop",
                        arm,
                        rep,
                        steps,
                        outcome=outcome,
                        goal_error=goal_error,
                        dt=scene.dt,
                        goal_tol=float(exp.primeGoal().epsilon()),
                    )
                    item.update(compare_to_full_soc(None, rows))
                    summaries.append(item)
        if "replay" not in modes:
            continue
        replay = {baseline: {arm: [] for arm in preparers} for baseline in planners}
        for k, state in enumerate(states[:steps]):
            obs = scene.observation(k, state[:2], state[2:])
            rng.shuffle(baseline_order)
            for baseline in baseline_order:
                for arm in order if k % 2 == 0 else order[::-1]:
                    planner = select_planner(baseline, arm)
                    planner.reset_for_comparison()
                    row = call(
                        planner,
                        scene,
                        objective,
                        k,
                        obs,
                        preparers[arm],
                        arm,
                        "replay",
                        rep,
                    )
                    replay[baseline][arm].append(row)
                    writer.writerow(dict(row, case=name, candidate=candidate_name))
                    # A different optimizer can produce a different plan for the same input.
                    if candidate_planner is not None and arm == "B":
                        check_replay_output(row, seen_inputs.setdefault(candidate_name, {}))
                    else:
                        check_replay_output(row, seen_inputs)
        for baseline, arms in replay.items():
            safe_pairs = [
                (a, b)
                for a, b in zip(arms["A"], arms.get("B", ()))
                if safe_plan(a)
                and safe_plan(b)
                and min(a["total_ms"], b["total_ms"]) > 0
            ]
            for arm in preparers:
                pairs = safe_pairs if arm == "B" else [(a, a) for a, _ in safe_pairs]
                item = summary(
                    arms[arm],
                    name,
                    "replay",
                    arm,
                    rep,
                    steps,
                    paired=pairs,
                    dt=scene.dt,
                )
                if candidate is None:
                    item["paired_safe_calls"] = None
                reference = (
                    replay.get("full-soc", {}).get(arm)
                    if baseline != "acados"
                    else None
                )
                item.update(compare_to_full_soc(reference, arms[arm]))
                summaries.append(item)
    return summaries


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cpu_affinity():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    if os.name == "nt":
        import ctypes

        mask, system = ctypes.c_size_t(), ctypes.c_size_t()
        win = ctypes.windll.kernel32
        win.GetCurrentProcess.restype = ctypes.c_void_p
        win.GetProcessAffinityMask.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        if win.GetProcessAffinityMask(
            win.GetCurrentProcess(), ctypes.byref(mask), ctypes.byref(system)
        ):
            return [i for i in range(mask.value.bit_length()) if (mask.value >> i) & 1]
    return None


def run(args):
    with tempfile.TemporaryDirectory(prefix="localplanner_input_") as build:
        return run_study(args, Path(build))


def run_study(args, build):
    started = perf_counter_ns()

    requested = args.baseline or (["all"] if args.raw_only else ["acados"])
    selected = [
        name
        for choice in requested
        for name in (BASELINES if choice == "all" else (choice,))
    ]
    if len(set(selected)) != len(selected):
        raise ValueError("baseline names must be distinct")
    fixed_normal = any(name != "acados" for name in selected)
    if args.raw_only and fixed_normal and "full-soc" not in selected:
        selected.insert(0, "full-soc")
    if fixed_normal and not (args.list_cases or args.export_scenes):
        try:
            from plannerbenchmark.fixed_normal.planner import (
                FixedNormalPlanner,
                EPSILON,
                TOLERANCES,
            )
            from plannerbenchmark.fixed_normal.model import SOLVER_SETTINGS
        except ModuleNotFoundError as exc:
            if exc.name == "clarabel":
                raise ValueError(
                    "the fixed-normal baselines need Clarabel 0.11.1; "
                    "run 'python tools/input_bench.py setup'"
                ) from exc
            raise
    if args.raw_only and args.candidate:
        raise ValueError(
            "--raw-only runs the baseline controls on the original input; omit --candidate"
        )
    mode = args.mode or ("replay" if args.raw_only else "both")
    modes = ("replay", "closed_loop") if mode == "both" else (mode.replace("-", "_"),)

    suite = expand_suite(args.suite, build)
    eligible = [
        n
        for n, c in suite["cases"].items()
        if args.split == "all" or c["split"] == args.split
    ]
    names = args.case or eligible
    if not names or len(set(names)) != len(names) or set(names) - set(eligible):
        raise ValueError("select distinct available cases in the requested split")
    if args.repeat < 1 or args.steps is not None and args.steps < 1:
        raise ValueError("repeat and steps must be positive")
    candidate_specs = (
        [None]
        if args.raw_only
        else args.candidate
        or [
            "inputs/nearest_three.py:prepare",
            "inputs/closest_approach_three.py:prepare",
        ]
    )
    if len(set(candidate_specs)) != len(candidate_specs):
        raise ValueError("candidate names must be distinct")
    root = args.suite.resolve().parent
    planner_path = root / suite["planner"]
    settings = yaml.safe_load(planner_path.read_text(encoding="utf-8"))
    if settings.get("name") != "AcadosMpc":
        raise ValueError(
            "this protocol expects one AcadosMpc point-robot configuration"
        )
    paths = {name: root / suite["cases"][name]["experiment"] for name in names}
    if args.export_scenes:
        args.export_scenes.mkdir(parents=True, exist_ok=False)
        catalogue = {}
        for name, path in paths.items():
            if Path(name).name != name or name in (".", ".."):
                raise ValueError(f"case name must be a filename for export: {name}")
            target = args.export_scenes / (name + ".yaml")
            shutil.copyfile(path, target)
            catalogue[name] = {
                k: v for k, v in suite["cases"][name].items() if k != "experiment"
            }
            catalogue[name].update(file=target.name, sha256=file_hash(target))
        (args.export_scenes / "catalogue.json").write_text(
            json.dumps(
                dict(source_revision=suite.get("source_revision"), cases=catalogue),
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"Exported {len(paths)} localPlannerBench scene files to {args.export_scenes}"
        )
        return 0
    if args.list_cases:
        print("case,split,family,obstacles,steps,dt_s")
        for name, path in paths.items():
            spec = yaml.safe_load(path.read_text(encoding="utf-8"))
            info = suite["cases"][name]
            print(
                f"{name},{info['split']},{info['family']},{len(spec['obstacles'])},{spec['T']},{spec['dt']}"
            )
        return 0
    from plannerbenchmark.generic.experiment import Experiment
    from plannerbenchmark.exec.acados_inputs import AcadosBuilds, AcadosInputs
    from plannerbenchmark.planner.acadosMpcPlanner import AcadosMpcConfig

    candidates = {
        spec: load_preparer(spec) if spec else None for spec in candidate_specs
    }
    policies = {spec: fn for spec, fn in candidates.items() if hasattr(fn, "acados_policy")}
    if policies and list(selected) != ["acados"]:
        raise ValueError("GRPO-Guided SQP requires --baseline acados")
    experiments = {name: Experiment(path) for name, path in paths.items()}
    replay_dir = root / suite["replay_directory"]
    states = {
        name: (
            reference_states(exp)
            if suite["cases"][name]["origin"] != "native"
            else load_states(replay_dir, name, paths[name], exp)
        )
        for name, exp in experiments.items()
    }
    if args.steps is not None and any(args.steps > e.T() for e in experiments.values()):
        raise ValueError("--steps exceeds a selected native scene duration")
    sources = {}
    for spec, function in candidates.items():
        if function is not None:
            try:
                path = inspect.getsourcefile(function)
            except TypeError:
                path = None
            sources[spec] = file_hash(path) if path else None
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
        protocol="point-mpc-input-ab-v3",
        split=args.split,
        prefix_steps=args.steps,
        candidate=candidate_specs[0] if len(candidate_specs) == 1 else None,
        candidates=sources,
        baselines=selected,
        modes=modes,
        arms=["A"] if args.raw_only else ["A", "B"],
        candidate_sha256=sources.get(candidate_specs[0])
        if len(candidate_specs) == 1
        else None,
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
        cpu_affinity=cpu_affinity(),
        threads={
            key: os.environ.get(key)
            for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        },
        packages={
            n: importlib.metadata.version(n)
            for n in (
                ("numpy", "casadi", "acados_template", "planarenvs", "gym")
                + (("clarabel",) if fixed_normal else ())
            )
        },
        cases={
            n: dict(
                scene_sha256=file_hash(paths[n]),
                replay_sha256=(
                    digest(states[n])
                    if suite["cases"][n]["origin"] != "native"
                    else file_hash(replay_dir / (n + ".csv.gz"))
                ),
                replay_source=(
                    "bounded_goal_driver_v1"
                    if suite["cases"][n]["origin"] != "native"
                    else "native_frozen_acados"
                ),
                **{
                    k: suite["cases"][n][k]
                    for k in ("split", "family", "origin", "seed")
                },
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
    if fixed_normal:
        manifest["fixed_normal"] = dict(
            source_revision=SOURCE_REVISION,
            backend="clarabel",
            solver_settings=SOLVER_SETTINGS,
            epsilon=str(EPSILON),
            tolerances={k: str(v) for k, v in vars(TOLERANCES).items()},
            normal_guide="constant-velocity ego, closest point of each relative chord",
            margin_m=0,
            reference="stage goal positions",
            position_weight="1/(H*(2*robot_radius)^2)",
            accel_weight="0.02/(H*max_accel^2)",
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
    builds = AcadosBuilds(build, settings)
    manifest["acados_builds"] = builds.builds
    if policies:
        folder = build / "grpo_guided_sqp"
        folder.mkdir()
        policy_builds = AcadosBuilds(folder, dict(settings, grpo_guided_sqp=True))
        manifest["policy_builds"] = policy_builds.builds
        manifest["solver_candidates"] = {
            spec: dict(method="grpo_guided_sqp", weights_sha256=file_hash(fn.weights), max_iter=40)
            for spec, fn in policies.items()
        }
    try:
        with (args.out / "calls.csv").open("x", encoding="utf-8", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=FIELDS)
            writer.writeheader()
            for name, exp in experiments.items():
                config = AcadosMpcConfig(**settings)
                planners = {
                    b: AcadosInputs(exp, builds)
                    if b == "acados"
                    else FixedNormalPlanner(b, config)
                    for b in selected
                }
                order = list(candidates)
                random.Random(f"{args.seed}/{name}/inputs").shuffle(order)
                seen_inputs = {}
                for spec in order:
                    case_rows = run_case(
                        name,
                        suite["cases"][name],
                        exp,
                        planners,
                        candidates[spec],
                        args.steps or exp.T(),
                        args.repeat,
                        args.seed,
                        writer,
                        states[name],
                        modes,
                        spec,
                        seen_inputs,
                        candidate_planner=AcadosInputs(exp, policy_builds, policies[spec].acados_policy)
                        if spec in policies else None,
                    )
                    for row in case_rows:
                        row.update(
                            candidate=spec,
                            split=suite["cases"][name]["split"],
                            family=suite["cases"][name]["family"],
                        )
                    summaries.extend(case_rows)
                    log.flush()
                    print(
                        f"{name} {spec or 'references'}: {sum(r['attempts'] for r in case_rows)} calls",
                        flush=True,
                    )
        with (args.out / "summary.csv").open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=summaries[0])
            writer.writeheader()
            writer.writerows(summaries)
        if not args.raw_only:
            from plannerbenchmark.exec.input_report import write_comparison

            write_comparison(args.out / "comparison.csv", summaries, args.seed)
        manifest["state"] = "complete"
    except BaseException as exc:
        manifest.update(
            state="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        manifest["elapsed_seconds"] = (perf_counter_ns() - started) / 1e9
        save()
        builds.solvers.clear()
    for s in summaries:
        detail = s["episode_outcome"]
        if s["mode"] == "replay" and s["arm"] == "B":
            speed = s["median_paired_speedup"]
            detail = (
                f"{s['paired_safe_calls']} jointly safe pairs, A/B {speed:.3f}x"
                if speed is not None
                else "0 jointly safe pairs"
            )
        if s["vs_full_soc_safe_pairs"] is not None:
            speed = s["median_speedup_vs_full_soc"]
            detail += (
                f"  {s['vs_full_soc_safe_pairs']} safe pairs vs full-soc, {speed:.3f}x"
                if speed is not None
                else "  0 safe pairs vs full-soc"
            )
        print(
            f"{s['case']} {s['baseline']} {s['mode']} {s['arm']}: {s['solved']}/{s['attempts']} solves, "
            f"p95 {s['p95_total_ms']:.3f} ms  {detail}"
        )
    print(f"Results: {args.out.resolve()}")
    return int(
        any(
            s["input_errors"] or s["solver_errors"] or s["invalid_plans"]
            for s in summaries
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("examples/point_robot/moving_obstacles/study.yaml"),
    )
    parser.add_argument(
        "--split", choices=("all", "native", "dev", "test"), default="all"
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="print the selected scene catalogue and exit",
    )
    parser.add_argument(
        "--export-scenes",
        type=Path,
        help="write the selected native-format experiment YAMLs to a new directory and exit",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        help="module:callable or file.py:callable, repeat to benchmark multiple input methods",
    )
    parser.add_argument(
        "--baseline",
        choices=("acados", *BASELINES, EXTRA_METHOD, "all"),
        action="append",
        help="MPC used in both arms (repeatable); all selects the eight published collision baselines",
    )
    parser.add_argument(
        "--list-baselines", action="store_true", help="list available MPCs and exit"
    )
    parser.add_argument(
        "--mode",
        choices=("replay", "closed-loop", "both"),
        help="default: both in A/B, replay with --raw-only",
    )
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="run the references on frozen original inputs, once per method",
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
        help="new directory for manifest and CSV results",
    )
    args = parser.parse_args(argv)
    if args.list_baselines:
        print("acados (author point-robot MPC, default A/B)")
        print("Clarabel collision baselines: " + ", ".join(BASELINES))
        print("Optional existing comparison method: " + EXTRA_METHOD)
        return 0
    if args.out is None and not args.list_cases and not args.export_scenes:
        parser.error("--out NEW_DIR is required for a run")
    try:
        return run(args)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
