"""Keep up to three discs with the smallest forecast clearance to an inertial ego path."""

import numpy as np


def prepare(obs):
    p = obs.parameters
    discs = p[:, 4:-1].reshape(len(p), -1, 3)
    ego = obs.position + (np.arange(len(p)) * obs.dt)[:, None] * obs.velocity
    clearance = (
        np.linalg.norm(discs[:, :, :2] - ego[:, None, :], axis=2)
        - discs[:, :, 2]
        - p[:, -1, None]
    )
    chosen = np.argsort(clearance.min(axis=0), kind="stable")[:3]
    return obs.select_obstacles(obs.obstacle_ids[i] for i in sorted(chosen))
