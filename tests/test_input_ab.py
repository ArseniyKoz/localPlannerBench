import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from plannerbenchmark.exec.input_ab import call, main, summary
from plannerbenchmark.exec.freeze_inputs import load_states
from inputs.hold_positions import prepare as hold_positions
from plannerbenchmark.input_ab import (
    Observation,
    Scene,
    frozen,
    identity,
    load_preparer,
    prepare,
)


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "examples/point_robot/moving_obstacles/suite.yaml"


def test_original_scenes():
    for name, sha in (
        (
            "crossing",
            "1d01307958d109250d4ca9e19d0f619b29688a97c834f2b7f01f9d2141cd54c8",
        ),
        (
            "oscillating",
            "465007654c96a5bbaaa22ec1513f7f4c8c1401bd3867a9ac9da219c918dbaefb",
        ),
    ):
        assert (
            hashlib.sha256(SUITE.with_name(name + ".yaml").read_bytes()).hexdigest()
            == sha
        )


def test_full_reference_tapes_and_corrupted_prefix(tmp_path):
    from plannerbenchmark.generic.experiment import Experiment

    directory = SUITE.parent / "replay"
    for name in ("crossing", "oscillating"):
        scene_path = SUITE.with_name(name + ".yaml")
        exp = Experiment(scene_path)
        states = load_states(directory, name, scene_path, exp)
        assert states.shape == (exp.T(), 4)
    meta = json.loads((directory / "generation.json").read_text())
    target = tmp_path / "oscillating.csv.gz"
    with gzip.open(directory / target.name, "rb") as source:
        lines = source.readlines()
    with gzip.open(target, "wb") as stream:
        stream.writelines(lines[:-1])
    (tmp_path / "generation.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="differ"):
        load_states(tmp_path, name, scene_path, exp)
    meta["cases"][name]["trace_sha256"] = hashlib.sha256(
        target.read_bytes()
    ).hexdigest()
    (tmp_path / "generation.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="incomplete"):
        load_states(tmp_path, name, scene_path, exp)


def observation():
    stage = [[0.0, 0.0, 1.0, 0.0, 0.0, y, 0.25, 0.2] for y in (0.0, 1.0, 2.0)]
    return Observation(
        0.0, 0.1, frozen([0, 0]), frozen([0, 0]), ("disc",), frozen(stage), 42
    )


def test_input_hook_isolated_and_validated(tmp_path):
    obs = observation()
    b = prepare(hold_positions, obs)
    np.testing.assert_array_equal(b[:, 5], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(obs.parameters[:, 5], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        obs.parameters.setflags(write=True)
    plugin = tmp_path / "candidate.py"
    plugin.write_text("def prepare(obs):\n    return obs.parameters.copy()\n")
    np.testing.assert_array_equal(
        prepare(load_preparer(str(plugin) + ":prepare"), obs), obs.parameters
    )
    for value in (
        np.zeros((2, 8)),
        np.full((3, 8), np.nan),
        np.full((3, 8), -1.0),
        obs.parameters.astype(complex),
    ):
        with pytest.raises(ValueError):
            prepare(lambda _: value, obs)


def circle_scene(position, bound, dt=1.0):
    obstacle = SimpleNamespace(name=lambda: "d", radius=lambda: 0.1, position=position)
    exp = SimpleNamespace(
        dt=lambda: dt,
        envName=lambda: "point-robot-acc-v0",
        n=lambda: 2,
        T=lambda: 1,
        obstacles=lambda: [obstacle],
        rBody=lambda: 0.1,
        initState=lambda: ([0.0, 0.0], [0.0, 0.0]),
        evaluatePrimeGoal=lambda t: [1.0, 0.0],
    )
    cfg = SimpleNamespace(N=1, robot_min_acc=-2.0, robot_max_acc=2.0)
    return Scene(exp, cfg, {"d": bound}, 1)


def test_swept_clearance_uses_true_motion_between_nodes():
    for position, bound in (
        (lambda t: [-1.0 + 2 * t, 0.15], 0.0),
        (lambda t: [2.0 + 2 * np.cos(2 * np.pi * t), 0.15], 8 * np.pi**2),
    ):
        scene = circle_scene(position, bound)
        quality = scene.evaluate(
            0, np.zeros(2), np.zeros(2), np.zeros((1, 2)), lambda *args: (0.0, 0.0, 0.0)
        )
        assert (
            np.linalg.norm(position(t=0.0)) > 0.2
            and np.linalg.norm(position(t=1.0)) > 0.2
        )
        assert (
            quality["step_clearance_lower_m"]
            <= -0.05
            <= quality["step_clearance_upper_m"]
        )
        assert quality["step_clearance_upper_m"] < 0
        assert (
            quality["step_clearance_upper_m"] - quality["step_clearance_lower_m"]
            <= 0.000101
        )


def test_failed_solver_fallback_and_invalid_input_do_not_count_as_solved():
    class Failed:
        last_status = 4

        def computeAction(self, *args, **kwargs):
            return np.zeros(2)

        def control_plan(self):
            return None

    obs = observation()
    failed = call(Failed(), None, None, 0, obs, identity, "B", "replay", 1)
    invalid = call(Failed(), None, None, 0, obs, lambda s: [0.0], "B", "replay", 1)
    assert (
        failed["outcome"] == "solver_failed"
        and failed["acados_status"] == 4
        and "ax" not in failed
    )
    assert invalid["outcome"] == "input_error" and "mpc_call_ms" not in invalid
    row = summary([failed, invalid], "s", "replay", "B", 1, 2)
    assert (
        row["attempts"],
        row["solved"],
        row["failed"],
        row["mpc_calls"],
        row["paired_safe_calls"],
    ) == (2, 0, 2, 1, 0)
    assert row["median_paired_speedup"] is None


def test_native_mpc_identity_control(tmp_path):
    pytest.importorskip("acados_template")
    if not os.environ.get("ACADOS_SOURCE_DIR"):
        pytest.skip("native acados build required")
    out = tmp_path / "aa"
    assert (
        main(
            [
                "--suite",
                str(SUITE),
                "--case",
                "crossing",
                "--steps",
                "5",
                "--repeat",
                "2",
                "--candidate",
                "plannerbenchmark.input_ab:identity",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    with (out / "calls.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 40
    grouped = {}
    for r in rows:
        assert r["outcome"] == "solved" and r["acados_status"] == "0"
        assert r["raw_sha256"] and r["input_sha256"]
        assert float(r["total_ms"]) == pytest.approx(
            float(r["mpc_call_ms"]) + float(r["input_ms"])
        )
        grouped.setdefault((r["mode"], r["repeat"], r["frame"]), {})[r["arm"]] = r
    for pair in grouped.values():
        a, b = pair["A"], pair["B"]
        for field in (
            "raw_sha256",
            "input_sha256",
            "ax",
            "ay",
            "raw_nominal_cost",
            "plan_clearance_lower_m",
            "next_x",
            "next_y",
        ):
            assert a[field] == b[field]
    manifest = json.loads((out / "manifest.json").read_text())
    assert (
        manifest["state"] == "complete"
        and manifest["cases"]["crossing"]["native_steps"] == 3000
    )
    assert manifest["cases"]["crossing"]["steps"] == 5
