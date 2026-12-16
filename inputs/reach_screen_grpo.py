"""Reachability v2 forecasts with the original GRPO-Guided SQP policy."""

from inputs import grpo_guided_sqp, reach_screen


def prepare(obs):
    """Validate the GRPO horizon, then use only the forecasts chosen by v2."""
    grpo_guided_sqp.prepare(obs)
    return reach_screen.prepare(obs)


prepare.acados_policy = grpo_guided_sqp.solve
prepare.weights = grpo_guided_sqp.WEIGHTS
