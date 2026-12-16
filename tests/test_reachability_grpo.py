from types import SimpleNamespace

import numpy as np
import pytest

from inputs import grpo_guided_sqp, reachability_grpo, reachability_selector
from plannerbenchmark.input_ab import Observation, prepared_input


@pytest.mark.parametrize(
    "distances, expected",
    [([12], ()), ([12, 2, 16], ("id1",)), ([1, 2], ("id0", "id1"))],
)
def test_original_v1_forecasts(distances, expected):
    p = np.zeros((21, 5 + 3 * len(distances)))
    p[:, 4:-1:3] = distances
    p[:, 6:-1:3] = 0.2
    p[:, -1] = 0.24
    obs = Observation(
        0,
        0.1,
        np.zeros(2),
        np.zeros(2),
        tuple(f"id{i}" for i in range(len(distances))),
        p,
        42,
    )
    selected = prepared_input(reachability_grpo.prepare, obs)
    reference = prepared_input(reachability_selector.prepare, obs)
    assert selected.obstacle_ids == reference.obstacle_ids == expected
    np.testing.assert_array_equal(selected.parameters, reference.parameters)
    assert reachability_grpo.prepare.acados_policy is grpo_guided_sqp.solve
    assert reachability_grpo.prepare.weights == grpo_guided_sqp.WEIGHTS


@pytest.mark.parametrize("status", [0, 2])
def test_no_discs_keeps_sqp_budget_without_actor(monkeypatch, status):
    solver = SimpleNamespace(_acados_ocp_solver=object(), control_plan=lambda: None)
    monkeypatch.setattr(grpo_guided_sqp, "start", lambda *args: (status, 3, 1.0))
    monkeypatch.setattr(
        grpo_guided_sqp, "state", lambda *args: pytest.fail("no disc features")
    )
    calls = []

    def step(q, n, alpha):
        calls.append((n, alpha))
        return 2, n, 1.0

    monkeypatch.setattr(grpo_guided_sqp, "step", step)
    if status == 0:
        solver._acados_ocp_solver = SimpleNamespace(
            get_flat=lambda name: np.zeros(40 if name == "u" else 84)
        )
        solver.control_plan = lambda: np.zeros((20, 2))
    _, _, stats = grpo_guided_sqp.solve(solver, SimpleNamespace(obstacle_ids=()))
    assert calls == ([(37, 1.0)] if status else [])
    assert stats["sqp"] == (40 if status else 3)
    assert stats["choice"] == ""
