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
from plannerbenchmark.fixed_normal import BASELINES, EXTRA_METHOD, SOURCE_REVISION


FIELDS = (
    "case",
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
    "outcome",
    "acados_status",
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
        raw_sha256=digest(
            [obs.time_s, obs.dt], obs.position, obs.velocity, obs.parameters
        ),
    )
    start = perf_counter_ns()
    try:
        inputs = prepare(preparer, obs)
        if hasattr(planner, "validate_input"):
            planner.validate_input(obs, inputs)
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
        if hasattr(planner, "solve_prepared"):
            action, plan, diagnostics = planner.solve_prepared(obs, inputs)
            row.update(diagnostics)
        else:
            action = planner.computeAction(
                obs.position, obs.velocity, stage_parameters=inputs
            )
            row["acados_status"] = planner.last_status
            plan = planner.control_plan() if planner.last_status == 0 else None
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
    checked = [r for r in rows if "baseline_outcome" in r]
    return dict(
        case=case,
        baseline=rows[0].get("baseline", "acados") if rows else None,
        mode=mode,
        repeat=rep,
        arm=arm,
        scheduled_scene_steps=steps,
        attempts=len(rows),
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


def run_case(
    name, config, exp, planners, candidate, steps, repeats, seed, writer, states, modes
):
    case_seed = int.from_bytes(
        hashlib.sha256(f"{seed}/{name}".encode()).digest()[:8], "big"
    )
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
        order = tuple(preparers) if rep % 2 else tuple(reversed(preparers))
        baseline_order = list(planners)
        rng = random.Random(case_seed + rep)
        rng.shuffle(baseline_order)
        if "closed_loop" in modes:
            for baseline in baseline_order:
                for arm in order:
                    rows, outcome, goal_error = closed_loop(
                        exp,
                        planners[baseline],
                        scene,
                        objective,
                        preparers[arm],
                        arm,
                        rep,
                    )
                    writer.writerows(dict(r, case=name) for r in rows)
                    item = summary(
                        rows,
                        name,
                        "closed_loop",
                        arm,
                        rep,
                        steps,
                        outcome=outcome,
                        goal_error=goal_error,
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
                planner = planners[baseline]
                for arm in order if k % 2 == 0 else order[::-1]:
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
                    writer.writerow(dict(row, case=name))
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
                item = summary(arms[arm], name, "replay", arm, rep, steps, paired=pairs)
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


def run(args):
    from plannerbenchmark.generic.experiment import Experiment
    from plannerbenchmark.planner.acadosMpcPlanner import (
        AcadosMpcConfig,
        AcadosMpcPlanner,
    )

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
    if fixed_normal:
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

    suite = yaml.safe_load(args.suite.read_text(encoding="utf-8"))
    names = args.case or list(suite["cases"])
    if len(set(names)) != len(names) or set(names) - suite["cases"].keys():
        raise ValueError("case names must be distinct entries in the suite")
    if args.repeat < 1 or args.steps is not None and args.steps < 1:
        raise ValueError("repeat and steps must be positive")
    candidate_spec = (
        None if args.raw_only else args.candidate or "inputs/hold_positions.py:prepare"
    )
    candidate = load_preparer(candidate_spec) if candidate_spec else None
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
        candidate_source = (
            inspect.getsourcefile(candidate) if candidate is not None else None
        )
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
        protocol="point-mpc-input-ab-v2",
        candidate=candidate_spec,
        baselines=selected,
        modes=modes,
        arms=["A"] if args.raw_only else ["A", "B"],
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
            for n in (
                ("numpy", "casadi", "acados_template", "planarenvs", "gym")
                + (("clarabel",) if fixed_normal else ())
            )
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
    try:
        with (args.out / "calls.csv").open("x", encoding="utf-8", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=FIELDS)
            writer.writeheader()
            for name, exp in experiments.items():
                with tempfile.TemporaryDirectory(prefix="input_ab_") as build:
                    config = AcadosMpcConfig(**settings)
                    planners = {
                        baseline: (
                            AcadosMpcPlanner(exp, build_directory=build, **settings)
                            if baseline == "acados"
                            else FixedNormalPlanner(baseline, config)
                        )
                        for baseline in selected
                    }
                    try:
                        summaries.extend(
                            run_case(
                                name,
                                suite["cases"][name],
                                exp,
                                planners,
                                candidate,
                                args.steps or exp.T(),
                                args.repeat,
                                args.seed,
                                writer,
                                states[name],
                                modes,
                            )
                        )
                    finally:
                        planners.clear()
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
        default=Path("examples/point_robot/moving_obstacles/suite.yaml"),
    )
    parser.add_argument(
        "--candidate",
        help="module:callable or file.py:callable, called immediately before the same MPC",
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
    if args.out is None:
        parser.error("--out NEW_DIR is required for a run")
    try:
        return run(args)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
