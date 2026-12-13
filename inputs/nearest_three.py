"""Pass the complete forecasts of up to three currently nearest discs."""

import numpy as np


def prepare(obs):
    centres = obs.parameters[0, 4:-1].reshape(-1, 3)[:, :2]
    distance_sq = np.sum((centres - obs.position) ** 2, axis=1)
    nearest = np.argsort(distance_sq, kind="stable")[:3]
    # Keep solver slots stable while the same objects are retained.
    return obs.select_obstacles(obs.obstacle_ids[i] for i in sorted(nearest))
