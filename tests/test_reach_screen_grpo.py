"""Exercise the same preparation and policy hand-off used in the paired run."""

from types import SimpleNamespace

import numpy as np
import pytest

from inputs import grpo_guided_sqp, reach_screen_grpo, reach_screen
from plannerbenchmark.exec.acados_inputs import AcadosInputs
from plannerbenchmark.exec.input_ab import call
from plannerbenchmark.input_ab import Observation, frozen, prepared_input


def observation(count):
    p = np.zeros((21, 5 + 3 * count))
    p[:, 2] = 4
    p[:, -1] = 0.24
    discs = p[:, 4:-1].reshape(21, count, 3)
    discs[:, :, 0] = np.arange(count, 0, -1) + 10
    discs[:, :, 2] = 0.22
    return Observation(
        0.0,
        0.1,
        frozen([0.0, 0.0]),
        frozen([0.0, 0.0]),
        tuple(f"d{i}" for i in range(count)),
        frozen(p),
        42,
    )


@pytest.mark.parametrize("count,kept", [(1, 1), (4, 4), (10, 3), (20, 3)])
def test_policy_receives_only_the_selected_columns(count, kept):
    obs = observation(count)
    selected = prepared_input(reach_screen.prepare, obs)
    assert selected.obstacle_ids == obs.obstacle_ids[-kept:]
    assert reach_screen_grpo.prepare.acados_policy is grpo_guided_sqp.solve
    assert reach_screen_grpo.prepare.weights == grpo_guided_sqp.WEIGHTS
    captured = []

    def policy(solver, state):
        captured.append(state)
        return None, None, {"acados_status": 2}

    solver = SimpleNamespace(reset_for_comparison=lambda: None)
    builds = SimpleNamespace(settings={}, for_size=lambda exp, n: (solver, 0.0))
    planner = AcadosInputs(None, builds, policy)
    row = call(planner, None, None, 0, obs, reach_screen_grpo.prepare, "B", "replay", 1)
    assert row["outcome"] == "solver_failed"
    assert row["mpc_obstacles"] == kept
    assert row["world_obstacles"] == count
    assert captured[0].obstacle_ids == selected.obstacle_ids
    np.testing.assert_array_equal(captured[0].parameters, selected.parameters)
    assert captured[0].parameters.shape == (21, 5 + 3 * kept)
    assert obs.parameters.shape == (21, 5 + 3 * count)


def test_wrong_step_rejected_before_running_grpo():
    with pytest.raises(ValueError, match="20 intervals"):
        reach_screen_grpo.prepare(SimpleNamespace(dt=0.01))
