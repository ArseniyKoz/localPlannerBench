"""Serkov's original full-horizon reachability selector with GRPO-Guided SQP."""

from inputs import grpo_guided_sqp, reachability_selector


def prepare(obs):
    """Validate the source scene before filtering. V1 can select zero discs."""
    grpo_guided_sqp.prepare(obs)
    return reachability_selector.prepare(obs)


prepare.acados_policy = grpo_guided_sqp.solve
prepare.weights = grpo_guided_sqp.WEIGHTS
