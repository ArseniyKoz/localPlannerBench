import numpy as np
import pytest

from inputs import adaptive_gating as gate
from inputs.closest_approach_three import prepare as closest_three
from methods.adaptive_gating.report import select
from methods.adaptive_gating.train import should_keep_full
from methods.adaptive_gating.benchmark import VALIDATION
from plannerbenchmark.input_ab import Observation, prepared_input


def observation(positions):
    n = len(positions)
    row = np.zeros(5 + 3 * n)
    row[2:4] = (2.0, 0.0)
    for i, x in enumerate(positions):
        row[4 + 3 * i:7 + 3 * i] = (x, 0.0, 0.1)
    row[-1] = 0.2
    return Observation(0.0, 0.1, np.zeros(2), np.zeros(2), tuple(map(str, range(n))),
                       np.tile(row, (3, 1)), 0)


@pytest.mark.parametrize("count", range(4))
def test_small_inputs_need_no_model(count, monkeypatch):
    def fail():
        pytest.fail("model lookup for a scene with at most three discs")

    monkeypatch.setattr(gate, "selected_threshold", fail)
    obs = observation(range(count))
    assert gate.prepare(obs) is obs.parameters
    assert gate.prepare_heuristic(obs) is obs.parameters


def test_both_policies_use_the_same_reduced_input(monkeypatch):
    obs = observation([5, 6, 2, 1, 2, 9])
    expected = prepared_input(closest_three, obs)
    monkeypatch.setattr(gate, "selected_threshold", lambda: 0.25)
    monkeypatch.setattr(gate, "model", lambda: (np.zeros(len(gate.FEATURES)),
                                               np.ones(len(gate.FEATURES)),
                                               np.zeros(len(gate.FEATURES)), -3.0))
    for candidate in (gate.prepare_heuristic, gate.prepare):
        actual = prepared_input(candidate, obs)
        assert actual.obstacle_ids == expected.obstacle_ids
        np.testing.assert_array_equal(actual.parameters, expected.parameters)


def test_keep_full_on_low_fourth_clearance_and_score_tie(monkeypatch):
    obs = observation([0.3, 0.4, 0.5, 0.6])
    monkeypatch.setattr(gate, "selected_threshold", lambda: 0.5)
    monkeypatch.setattr(gate, "model", lambda: (np.zeros(len(gate.FEATURES)),
                                               np.ones(len(gate.FEATURES)),
                                               np.zeros(len(gate.FEATURES)), 0.0))
    for candidate in (gate.prepare_heuristic, gate.prepare):
        assert candidate(obs) is obs.parameters


def test_replay_labels_are_relative_to_safe_full_mpc():
    full = dict(outcome="solved", plan_clearance_lower_m="0.25", ax="0.0", ay="0.0")
    assert should_keep_full(dict(outcome="solver_failed"), full) is None
    assert should_keep_full(full, dict(outcome="solver_failed")) is True
    assert should_keep_full(full, dict(full, plan_clearance_lower_m="0.05")) is True
    assert should_keep_full(full, dict(full, ax="0.26")) is True
    assert should_keep_full(full, dict(full, plan_clearance_lower_m="0.24", ax="0.2")) is False


def test_threshold_selection_prioritizes_closed_loop_safety():
    base = dict(safe_goals=12, collision_episodes=1, p95_total_ms=10.0)
    outcomes = [(12, 1, 9.0), (12, 1, 8.0), (11, 1, 6.0), (12, 2, 5.0)]
    comparisons = {
        candidate: {"A": {"closed_loop": base},
                    "B": {"closed_loop": dict(safe_goals=goals, collision_episodes=hits,
                                            p95_total_ms=latency)}}
        for candidate, (goals, hits, latency) in zip(VALIDATION, outcomes)
    }
    policy = select(dict(comparisons=comparisons, manifest_sha256="validation"))
    assert policy["threshold"] == 0.10
    assert policy["meets_validation_safety"]
