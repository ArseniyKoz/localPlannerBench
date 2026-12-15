"""Filter MPC obstacle inputs with a development-trained NumPy MLP."""

from pathlib import Path

import numpy as np

from methods.imitation_learning.features import (
    FEATURE_NAMES,
    extract_features,
    probabilities,
)


WEIGHTS = Path(__file__).resolve().parents[1] / "methods/imitation_learning/weights.npz"
with np.load(WEIGHTS, allow_pickle=False) as model:
    if tuple(model["feature_names"]) != FEATURE_NAMES:
        raise ValueError(
            "imitation learning weights use an incompatible feature schema"
        )
    MEAN, SCALE = model["mean"], model["scale"]
    LAYERS = tuple((model[f"w{i}"], model[f"b{i}"]) for i in range(3))
    THRESHOLD = float(model["threshold"])


def prepare(obs):
    if not obs.obstacle_ids:
        return obs.select_obstacles(())
    scores = probabilities(extract_features(obs), MEAN, SCALE, LAYERS)
    return obs.select_obstacles(
        name for name, score in zip(obs.obstacle_ids, scores) if score >= THRESHOLD
    )
