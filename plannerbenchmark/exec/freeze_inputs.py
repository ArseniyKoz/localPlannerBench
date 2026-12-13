"""Freeze a full decision-state tape using the native Gym plant and upstream MPC fallback."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import yaml

from plannerbenchmark.input_ab import Scene

HEADER = ("frame", "time_s", "x", "y", "vx", "vy", "ax", "ay", "driver_status")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_states(directory, name, scene_path, exp):
    metadata = json.loads((directory / "generation.json").read_text(encoding="utf-8"))[
        "cases"
    ][name]
    path = directory / (name + ".csv.gz")
    if metadata["scene_sha256"] != sha(scene_path) or metadata["trace_sha256"] != sha(
        path
    ):
        raise ValueError(
            f"{name}: frozen inputs or source scene differ from their generation manifest"
        )
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != HEADER:
            raise ValueError(f"{name}: unsupported replay CSV header")
        rows = list(reader)
    if len(rows) != exp.T() or [int(row["frame"]) for row in rows] != list(
        range(exp.T())
    ):
        raise ValueError(f"{name}: incomplete or unordered native frame sequence")
    if (
        metadata["steps"] != exp.T()
        or metadata["dt"] != exp.dt()
        or sum(int(row["driver_status"]) != 0 for row in rows)
        != metadata["reference_fallback_steps"]
    ):
        raise ValueError(f"{name}: generation counters differ from the reference tape")
    values = np.asarray([[float(row[k]) for k in HEADER[1:-1]] for row in rows])
    dt = exp.dt()
    if not np.isfinite(values).all() or not np.allclose(
        values[:, 0], np.arange(len(rows)) * dt, rtol=0.0, atol=1e-10
    ):
        raise ValueError(f"{name}: invalid recorded time or state")
    state, action = values[:, 1:5], values[:, 5:7]
    if (
        not np.allclose(state[0], np.concatenate(exp.initState()), rtol=0.0, atol=1e-9)
        or not np.allclose(
            state[1:, :2],
            state[:-1, :2] + dt * state[:-1, 2:] + 0.5 * dt**2 * action[:-1],
            atol=1e-6,
            rtol=0.0,
        )
        or not np.allclose(
            state[1:, 2:], state[:-1, 2:] + dt * action[:-1], atol=1e-6, rtol=0.0
        )
    ):
        raise ValueError(
            f"{name}: replay tape does not follow the source point-robot dynamics"
        )
    return state


def freeze(suite_path, out):
    from plannerbenchmark.generic.experiment import Experiment
    from plannerbenchmark.planner.acadosMpcPlanner import AcadosMpcPlanner

    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    root = suite_path.resolve().parent
    planner_path = root / suite["planner"]
    settings = yaml.safe_load(planner_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    backend = subprocess.run(
        ["git", "-C", os.environ["ACADOS_SOURCE_DIR"], "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
    )
    manifest = dict(
        source_revision=suite["source_revision"],
        planner_sha256=sha(planner_path),
        acados_revision=backend.stdout.strip() or None,
        python=platform.python_version(),
        origin="Simulated with the authors' scene and the open AcadosMpc, including its native fallback.",
        cases={},
    )
    for name, cfg in suite["cases"].items():
        path = root / cfg["experiment"]
        exp = Experiment(path)
        with tempfile.TemporaryDirectory(prefix="input_ab_data_") as build:
            planner = AcadosMpcPlanner(exp, build_directory=build, **settings)
            env = exp.env(render=False)
            try:
                scene = Scene(
                    exp,
                    planner.config,
                    cfg["obstacle_acceleration_bounds_mps2"],
                    exp.T(),
                )
                state = env.reset(pos=exp.initState()[0], vel=exp.initState()[1])
                exp.addScene(env)
                planner.reset_for_comparison()
                tape = out / (name + ".csv.gz")
                fallbacks = 0
                with (
                    tape.open("xb") as file,
                    gzip.GzipFile(
                        fileobj=file, filename="", mode="wb", mtime=0
                    ) as zipped,
                ):
                    with io.TextIOWrapper(
                        zipped, encoding="utf-8", newline=""
                    ) as stream:
                        writer = csv.writer(stream, lineterminator="\n")
                        writer.writerow(HEADER)
                        for k in range(exp.T()):
                            obs = scene.observation(k, state["x"], state["xdot"])
                            # Exactly the action returned by the upstream driver, including a failed solve's fallback.
                            action = planner.computeAction(
                                obs.position,
                                obs.velocity,
                                stage_parameters=obs.parameters,
                            )
                            if not np.isfinite(action).all():
                                raise ValueError(
                                    f"{name}/{k}: nonfinite reference driver action"
                                )
                            writer.writerow(
                                (
                                    k,
                                    obs.time_s,
                                    *obs.position,
                                    *obs.velocity,
                                    *action,
                                    planner.last_status,
                                )
                            )
                            fallbacks += planner.last_status != 0
                            state, _, done, _ = env.step(action)
                            if done and k + 1 < exp.T():
                                raise ValueError(
                                    f"{name}: reference simulator terminated at step {k + 1}"
                                )
                manifest["cases"][name] = dict(
                    scene_sha256=sha(path),
                    trace_sha256=sha(tape),
                    steps=exp.T(),
                    dt=exp.dt(),
                    reference_fallback_steps=fallbacks,
                )
            finally:
                env.close()
                del planner
    (out / "generation.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["cases"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("examples/point_robot/moving_obstacles/suite.yaml"),
    )
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    freeze(options.suite, options.out)
