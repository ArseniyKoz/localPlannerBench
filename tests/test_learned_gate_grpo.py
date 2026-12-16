from dataclasses import replace

import numpy as np
import pytest

from inputs import adaptive_gating, grpo_guided_sqp, learned_gate_grpo
from plannerbenchmark.input_ab import Observation, prepared_input


def scene(n):
    params = np.zeros((21, 5 + 3 * n))
    params[:, 2] = 3
    params[:, 4:-1:3] = np.arange(n, 0, -1)
    params[:, 6:-1:3] = 0.2
    params[:, -1] = 0.24
    return Observation(
        0.0, 0.1, np.zeros(2), np.zeros(2), tuple(f"d{i}" for i in range(n)), params, 42
    )


@pytest.mark.parametrize("n", [1, 4, 10, 20])
def test_gate_and_original_actor(n):
    obs = scene(n)
    actual = prepared_input(learned_gate_grpo.prepare, obs)
    expected = prepared_input(adaptive_gating.prepare, obs)
    assert actual.obstacle_ids == expected.obstacle_ids
    np.testing.assert_array_equal(actual.parameters, expected.parameters)
    assert learned_gate_grpo.prepare.acados_policy is grpo_guided_sqp.solve
    assert learned_gate_grpo.prepare.weights == grpo_guided_sqp.WEIGHTS


@pytest.mark.parametrize("risk, keep", [(0.0, 3), (1.0, 10)])
def test_gate_controls_grpo_forecasts(monkeypatch, risk, keep):
    monkeypatch.setattr(adaptive_gating, "risk", lambda *args: risk)
    obs = scene(10)
    result = prepared_input(learned_gate_grpo.prepare, obs)
    assert result.obstacle_ids == obs.obstacle_ids[-keep:]
    state = replace(obs, obstacle_ids=result.obstacle_ids, parameters=result.parameters)
    assert grpo_guided_sqp.features(state, None)[1] == pytest.approx(keep / 20)


def test_incompatible_horizon():
    with pytest.raises(ValueError, match="20 intervals"):
        learned_gate_grpo.prepare(replace(scene(10), dt=0.01))
