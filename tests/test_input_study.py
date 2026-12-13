import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from plannerbenchmark.exec.input_ab import call, main
from plannerbenchmark.fixed_normal.planner import FixedNormalPlanner
from plannerbenchmark.generic.experiment import Experiment
from plannerbenchmark.input_ab import MPCInput, Observation, Scene, prepared_input
from plannerbenchmark.input_study import expand_suite, reference_states

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "examples/point_robot/moving_obstacles/study.yaml"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_complete_catalogue_and_deterministic_reference(tmp_path):
    cases = expand_suite(STUDY, tmp_path)["cases"]
    assert Counter(c["split"] for c in cases.values()) == {
        "native": 2,
        "dev": 32,
        "test": 128,
    }
    group = Counter(
        (c["family"], len(c["obstacle_acceleration_bounds_mps2"]), c["split"])
        for c in cases.values()
        if c["origin"] == "generated"
    )
    assert len(group) == 32
    assert all(n == (8 if split == "test" else 2) for (_, _, split), n in group.items())
    paths = [c["experiment"] for c in cases.values()]
    hashes = [hashlib.sha256(p.read_bytes()).digest() for p in paths]
    assert len(set(hashes)) == 162
    again = expand_suite(STUDY, tmp_path)["cases"]
    assert hashes == [
        hashlib.sha256(c["experiment"].read_bytes()).digest() for c in again.values()
    ]
    exp = Experiment(cases["oscillating-n20-s09"]["experiment"])
    tape = reference_states(exp)
    np.testing.assert_array_equal(tape, reference_states(exp))
    np.testing.assert_allclose(
        tape[1:, :2] - tape[:-1, :2],
        0.5 * exp.dt() * (tape[1:, 2:] + tape[:-1, 2:]),
        atol=1e-12,
    )
    assert len(exp.obstacles()) == 20 and tape.shape == (100, 4)


def test_id_order_empty_subset_and_rejected_ambiguous_matrices():
    p = np.tile([0, 0, 1, 0, 4, 5, 0.2, 7, 8, 0.4, 0.3], (3, 1)).astype(float)
    obs = Observation(0.0, 0.1, np.zeros(2), np.zeros(2), ("a", "b"), p, 0)
    sel = prepared_input(lambda o: o.select_obstacles(["b", "a"]), obs)
    assert sel.obstacle_ids == ("b", "a")
    np.testing.assert_array_equal(sel.parameters[:, 4:7], p[:, 7:10])
    assert prepared_input(lambda o: o.select_obstacles([]), obs).parameters.shape == (
        3,
        5,
    )
    for ids in (["a", "a"], ["missing"]):
        with pytest.raises(ValueError, match="IDs"):
            obs.select_obstacles(ids)
    with pytest.raises(ValueError, match="shape"):
        prepared_input(lambda _: MPCInput(("a",), p), obs)


def test_omitted_colliding_disk_still_scored_on_full_world():
    cfg = SimpleNamespace(
        N=2,
        robot_max_vel=2.0,
        robot_min_vel=-2.0,
        robot_max_acc=2.0,
        robot_min_acc=-2.0,
    )
    obs0 = SimpleNamespace(
        name=lambda: "hidden", radius=lambda: 0.3, position=lambda t: [0.0, 0.0]
    )
    obs1 = SimpleNamespace(
        name=lambda: "kept", radius=lambda: 0.3, position=lambda t: [4.0, 4.0]
    )
    exp = SimpleNamespace(
        dt=lambda: 0.1,
        T=lambda: 4,
        n=lambda: 2,
        envName=lambda: "point-robot-acc-v0",
        obstacles=lambda: [obs0, obs1],
        rBody=lambda: 0.2,
        initState=lambda: (np.zeros(2), np.zeros(2)),
        evaluatePrimeGoal=lambda t: [2.0, 0.0],
    )
    scene = Scene(exp, cfg, {"hidden": 0.0, "kept": 0.0}, 3)
    raw = scene.observation(0, np.zeros(2), np.zeros(2))
    for ids in ([], ["kept"]):
        r = call(
            FixedNormalPlanner("nodes", cfg),
            scene,
            lambda *args: (0.0, 0.0, 0.0),
            0,
            raw,
            lambda o: o.select_obstacles(ids),
            "B",
            "replay",
            1,
        )
        assert (
            r["outcome"] == "solved"
            and r["plan_clearance_upper_m"] < 0
            and r["initially_overlapping"]
        )
        assert r["world_obstacles"] == 2 and r["mpc_obstacles"] == len(ids)


def test_real_acados_variable_size_multi_candidate_and_cluster_counts(tmp_path):
    plugin = tmp_path / "variable.py"
    plugin.write_text(
        "def prepare(obs):\n    n = round(obs.time_s / obs.dt) % 3\n    return obs.select_obstacles(obs.obstacle_ids[:n])\n",
        encoding="utf-8",
    )
    out = tmp_path / "run"
    method = str(plugin) + ":prepare"
    other = "plannerbenchmark.input_ab:identity"
    args = [
        "--suite",
        str(STUDY),
        "--case",
        "crossing-n04-s00",
        "--steps",
        "3",
        "--candidate",
        method,
        "--candidate",
        other,
        "--out",
        str(out),
    ]
    assert main(args) == 0
    calls = read(out / "calls.csv")
    assert len(calls) == 24
    assert {r["outcome"] for r in calls} == {"solved"}
    assert {
        r["mpc_obstacles"]
        for r in calls
        if r["candidate"] == method and r["arm"] == "B"
    } == {"0", "1", "2"}
    for r in calls:
        assert int(r["world_obstacles"]) == 4
        assert len(json.loads(r["selected_ids"])) == int(r["mpc_obstacles"])
        assert float(r["total_ms"]) + float(r["solver_setup_ms"]) == pytest.approx(
            float(r["wall_with_setup_ms"])
        )
    identical = [r for r in calls if r["candidate"] == other]
    for i in range(3):
        for mode in ("replay", "closed_loop"):
            a, b = [r for r in identical if r["frame"] == str(i) and r["mode"] == mode]
            assert (a["input_sha256"], a["ax"], a["ay"]) == (
                b["input_sha256"],
                b["ax"],
                b["ay"],
            )
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert {m["mpc_obstacles"] for m in manifest["acados_builds"]} == {0, 1, 2, 4}
    assert {
        m["mpc_obstacles"]: m["collision_weight"] for m in manifest["acados_builds"]
    } == {k: 0.01 * k / 4 for k in (0, 1, 2, 4)}
    comparison = read(out / "comparison.csv")
    assert {r["candidate"] for r in comparison} == {method, other}
    assert all(r["scenarios"] == "1" and r["ci95_low"] == "" for r in comparison)
