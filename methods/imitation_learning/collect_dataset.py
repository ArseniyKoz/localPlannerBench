"""Label the development replay with successful Full MPC acceleration plans."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from methods.imitation_learning.features import FEATURE_NAMES, discs, extract_features


CONFIG = Path(__file__).with_name("config.json")


def expert_clearance(obs, controls):
    """Per-disc gap at all knots of the benchmark's double-integrator rollout."""
    dt = obs.dt
    speeds = np.vstack((obs.velocity, obs.velocity + np.cumsum(dt * controls, axis=0)))
    increments = dt * speeds[:-1] + 0.5 * dt**2 * controls
    positions = np.vstack((obs.position, obs.position + np.cumsum(increments, axis=0)))
    forecast = discs(obs)
    gaps = (
        np.linalg.norm(positions[:, None, :] - forecast[:, :, :2], axis=2)
        - forecast[:, :, 2]
        - obs.parameters[:, -1, None]
    )
    return gaps.min(axis=0)


def collect(config, work, case_names=None, steps=None):
    import yaml

    from plannerbenchmark.exec.acados_inputs import AcadosBuilds, AcadosInputs
    from plannerbenchmark.generic.experiment import Experiment
    from plannerbenchmark.input_ab import Scene
    from plannerbenchmark.input_study import expand_suite, reference_states

    suite_path = Path(config["suite"])
    # expand_suite expects a scratch directory with room for generated YAMLs.
    suite = expand_suite(suite_path, work)
    settings = yaml.safe_load(suite["planner"].read_text(encoding="utf-8"))
    builds = AcadosBuilds(work, settings)
    cases = {
        name: case
        for name, case in suite["cases"].items()
        if case["split"] == "dev"
        and case["origin"] == "generated"
        and case["seed"]
        in (config["train_scene_seed"], config["validation_scene_seed"])
    }
    if case_names and set(case_names) - cases.keys():
        raise ValueError(
            "choose generated development cases from the configured scene seeds"
        )
    records, features, gaps, scenes, frames, obstacle_ids = [], [], [], [], [], []
    for name in case_names or sorted(cases):
        case = cases[name]
        exp = Experiment(case["experiment"])
        planner = AcadosInputs(exp, builds)
        n = exp.T() if steps is None else steps
        case_seed = int.from_bytes(
            hashlib.sha256(f"{config['seed']}/{name}".encode()).digest()[:8], "big"
        )
        scene = Scene(
            exp, planner.config, case["obstacle_acceleration_bounds_mps2"], n, case_seed
        )
        report = dict(
            scene=name,
            seed=case["seed"],
            observations=n,
            solved=0,
            invalid_plan=0,
            failed_statuses={},
        )
        for k, state in enumerate(reference_states(exp)[:n]):
            obs = scene.observation(k, state[:2], state[2:])
            planner.reset_for_comparison()
            action, controls, diagnostics = planner.solve_prepared(obs, obs.parameters)
            if diagnostics["acados_status"] != 0:
                status = str(diagnostics["acados_status"])
                report["failed_statuses"][status] = (
                    report["failed_statuses"].get(status, 0) + 1
                )
                continue
            if (
                controls is None
                or controls.shape != (scene.horizon, 2)
                or not np.isfinite(controls).all()
                or not np.array_equal(action, controls[0])
            ):
                report["invalid_plan"] += 1
                continue
            features.append(extract_features(obs))
            gaps.append(expert_clearance(obs, controls))
            scenes.extend([name] * len(obs.obstacle_ids))
            frames.extend([k] * len(obs.obstacle_ids))
            obstacle_ids.extend(obs.obstacle_ids)
            report["solved"] += 1
        records.append(report)
        print(f"{name}: {report['solved']}/{n} expert solves", flush=True)
    if not features:
        raise ValueError("Full MPC produced no successful plans")
    gaps = np.concatenate(gaps)
    return (
        dict(
            features=np.concatenate(features),
            feature_names=FEATURE_NAMES,
            labels=gaps < config["teacher_margin_m"],
            clearance_m=gaps,
            scene=scenes,
            frame=frames,
            obstacle_id=obstacle_ids,
        ),
        records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--case", action="append")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="imitation-expert-") as temporary:
        data, records = collect(config, Path(temporary), args.case, args.steps)
    np.savez_compressed(args.out / "dataset.npz", **data)
    metadata = dict(
        config=config,
        scenes=records,
        rows=len(data["labels"]),
        positive_rows=int(data["labels"].sum()),
    )
    (args.out / "dataset.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{metadata['rows']} rows, {metadata['positive_rows']} positive", flush=True)


if __name__ == "__main__":
    main()
