"""Learned forecast gating with the pretrained GRPO-Guided SQP solver."""

from inputs import adaptive_gating, grpo_guided_sqp


def prepare(obs):
    """Check the GRPO horizon and apply the original trained gate."""
    grpo_guided_sqp.prepare(obs)
    return adaptive_gating.prepare(obs)


prepare.acados_policy = grpo_guided_sqp.solve
prepare.weights = grpo_guided_sqp.WEIGHTS
