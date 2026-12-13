import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from plannerbenchmark.exec.input_ab import call, compare_to_full_soc, main
from plannerbenchmark.fixed_normal import BASELINES, EXTRA_METHOD, SOURCE_REVISION
from plannerbenchmark.fixed_normal.baselines import METHODS
from plannerbenchmark.fixed_normal.planner import (
    EPSILON,
    IMPLEMENTATIONS,
    TOLERANCES,
    FixedNormalPlanner,
    build_case,
)
from plannerbenchmark.fixed_normal.problem import Case, Obstacle
from plannerbenchmark.fixed_normal.trial import trial
from plannerbenchmark.input_ab import Observation, frozen


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "examples/point_robot/moving_obstacles/suite.yaml"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def original_midstep():
    # analytic-midstep from the source smoke suite at SOURCE_REVISION.
    return Case(
        "analytic-midstep",
        0.5,
        np.array([1.02, 0]),
        np.array([-0.4, 0]),
        np.array([[1.02, 0]]),
        np.array([[1.6, 0]]),
        0.0,
        1.0,
        6.0,
        3.0,
        0.25,
        0.0,
        (Obstacle(0.75, np.zeros((2, 2)), np.array([[1.0, 0.0]])),),
    )


def test_published_algorithms_and_optional_submission_on_original_oracle():
    assert set(METHODS) == set(BASELINES) and len(BASELINES) == 8
    expected = {
        "nodes": ("rejected", 1, 0),
        "safe-1": ("reported_infeasible", 1, 0),
        "safe-2": ("reported_infeasible", 1, 0),
        "safe-4": ("feasible_only", 1, 0),
        "full-soc": ("certified_gap", 0, 1),
        "exchange": ("certified_gap", None, 0),
        "promote-1": ("certified_gap", 1, 1),
        "promote-2": ("certified_gap", 2, 1),
        EXTRA_METHOD: ("certified_gap", 2, 1),
    }
    case = original_midstep()
    for name, (outcome, qps, socps) in expected.items():
        row, events, plan = trial(
            case,
            case.rational(),
            IMPLEMENTATIONS[name],
            TOLERANCES,
            EPSILON,
            float("inf"),
            42,
            return_plan=True,
        )
        assert row["error"] is None and row["outcome"] == outcome, name
        assert row["common_socps"] == socps
        if qps is not None:
            assert row["common_qps"] == qps
        else:
            assert row["common_qps"] > 1
        if outcome == "certified_gap":
            assert row["U"] == pytest.approx(5.76, abs=1e-4)
            assert 0 <= row["gap"] <= float(EPSILON)
        assert (plan is not None) == (outcome in ("certified_gap", "feasible_only"))
        if plan is not None:
            assert plan.shape == (1, 2) and any(e["feasible"] for e in events)
        if name == "nodes":
            assert row["miss_between_nodes"]


def test_adapter_uses_prepared_goals_and_obstacles_and_rejects_unsupported_radii():
    config = SimpleNamespace(
        N=2,
        robot_min_vel=-2.0,
        robot_max_vel=2.0,
        robot_min_acc=-3.0,
        robot_max_acc=3.0,
    )
    params = np.tile([0.0, 0.0, 2.0, 0.0, 1.0, 0.8, 0.2, 0.3], (3, 1))
    obs = Observation(
        1.0, 0.1, frozen([0.1, 0.0]), frozen([0.4, 0.1]), ("disc",), frozen(params), 7
    )
    prepared = params.copy()
    prepared[:, 4] += [0.0, 0.1, 0.2]
    prepared[1:, 2:4] += 0.2
    planner = FixedNormalPlanner("nodes", config)
    planner.validate_input(obs, prepared)
    case = build_case(obs, prepared, config)
    np.testing.assert_array_equal(case.reference, prepared[1:, 2:4])
    np.testing.assert_array_equal(case.obstacles[0].centers, prepared[:, 4:6])
    assert np.all(np.linalg.norm(case.obstacles[0].normals, axis=1) <= 1.0)
    assert case.position_weight == pytest.approx(1 / (2 * 0.6**2))
    assert case.accel_weight == pytest.approx(0.02 / (2 * 3**2))
    prepared[2, 6] += 0.1
    r = call(planner, None, None, 0, obs, lambda _: prepared, "B", "replay", 1)
    assert (
        r["outcome"] == "input_error"
        and "mpc_call_ms" not in r
        and "constant" in r["error"]
    )
    prepared[2, 6] = prepared[0, 6]
    prepared[:, 0] += 1.0
    with pytest.raises(ValueError, match="start metadata"):
        planner.validate_input(obs, prepared)


def test_full_soc_speedups_use_only_matched_inputs_and_safe_pairs():
    def row(frame, cell, elapsed, lower):
        return dict(
            frame=frame,
            raw_sha256=str(frame),
            input_sha256=cell,
            total_ms=elapsed,
            outcome="solved",
            plan_clearance_lower_m=lower,
            raw_nominal_cost=elapsed + 1.0,
        )

    ref = [row(i, "same", 6.0, 1.0) for i in range(3)]
    candidate = [
        row(0, "same", 2.0, 0.0),
        row(1, "different", 1.0, 1.0),
        row(2, "same", 1.0, -0.1),
    ]
    result = compare_to_full_soc(ref, candidate)
    assert (
        result["vs_full_soc_same_inputs"] == 2 and result["vs_full_soc_safe_pairs"] == 1
    )
    assert (
        result["median_speedup_vs_full_soc"] == 3
        and result["mean_cost_delta_vs_full_soc"] == -4.0
    )
    with pytest.raises(ValueError, match="unmatched"):
        compare_to_full_soc(ref, candidate[::-1])

    ref[0]["conic_U"] = ref[2]["conic_U"] = 1.0
    ref[2]["outcome"] = "solver_error"
    for r in candidate:
        r.update(outcome="reported_infeasible", baseline_outcome="reported_infeasible")
    result = compare_to_full_soc(ref, candidate)
    assert result["false_infeasible_vs_full_soc"] == 1
    assert result["vs_full_soc_safe_pairs"] == 0
    assert result["median_speedup_vs_full_soc"] is None


def test_all_references_through_team_cli(tmp_path):
    out = tmp_path / "raw"
    assert (
        main(["--suite", str(SUITE), "--raw-only", "--steps", "2", "--out", str(out)])
        == 0
    )
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert manifest["state"] == "complete" and tuple(manifest["baselines"]) == BASELINES
    assert (
        manifest["arms"] == ["A"]
        and manifest["modes"] == ["replay"]
        and manifest["candidate"] is None
    )
    assert manifest["fixed_normal"]["source_revision"] == SOURCE_REVISION
    calls = rows(out / "calls.csv")
    summary_rows = rows(out / "summary.csv")
    assert len(calls) == 2 * 2 * 8 and len(summary_rows) == 2 * 8
    for r in calls:
        assert r["acados_status"] == "" and r["baseline_outcome"] == "certified_gap"
        assert int(r["common_qps"]) + int(r["common_socps"]) >= 1 and r["arm"] == "A"
    for s in summary_rows:
        assert (
            s["vs_full_soc_same_inputs"],
            s["vs_full_soc_safe_pairs"],
            s["paired_safe_calls"],
        ) == ("2", "2", "")
        if s["baseline"] == "full-soc":
            assert float(s["median_speedup_vs_full_soc"]) == 1
            assert float(s["mean_cost_delta_vs_full_soc"]) == 0


def test_optional_method_same_controller_in_ab_and_closed_loop(tmp_path):
    out = tmp_path / "ab"
    assert (
        main(
            [
                "--suite",
                str(SUITE),
                "--baseline",
                EXTRA_METHOD,
                "--candidate",
                "plannerbenchmark.input_ab:identity",
                "--case",
                "crossing",
                "--steps",
                "2",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    table = rows(out / "calls.csv")
    assert len(table) == 8 and {r["baseline"] for r in table} == {EXTRA_METHOD}
    for mode in ("replay", "closed_loop"):
        for frame in ("0", "1"):
            a, b = sorted(
                (r for r in table if r["mode"] == mode and r["frame"] == frame),
                key=lambda r: r["arm"],
            )
            for f in (
                "raw_sha256",
                "input_sha256",
                "ax",
                "ay",
                "conic_U",
                "conic_L",
                "next_x",
                "next_y",
            ):
                assert a[f] == b[f]
