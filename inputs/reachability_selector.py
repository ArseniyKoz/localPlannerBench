"""Screen moving discs against the point-robot MPC's reachable region.

The study uses hard componentwise acceleration limits of ±2 m/s². Its
analytic disc trajectories have centre acceleration norm below 3.1 m/s².
Use the full input for scenes with different bounds. This geometric screen
preserves potentially active collision constraints. Removing the potential
of a distant disc can still change the optimized trajectory.
"""

import numpy as np


ROBOT_ACCELERATION_BOUND = 2.0
OBSTACLE_ACCELERATION_BOUND = 3.1
COLLISION_SAFETY_FACTOR = 1.10
GUARD_DISTANCE_M = 0.20


def prepare(obs):
    parameters = obs.parameters
    count = len(obs.obstacle_ids)
    if not count or len(parameters) < 2 or not np.isfinite(obs.dt) or obs.dt <= 0:
        return parameters

    discs = parameters[:, 4:-1].reshape(len(parameters), count, 3)
    times = np.arange(len(parameters))[:, None, None] * obs.dt
    relative_coast = obs.position + times * obs.velocity - discs[:, :, :2]
    reach = 0.5 * ROBOT_ACCELERATION_BOUND * times**2
    lower = relative_coast - reach
    upper = relative_coast + reach

    # Relative to the disc's chord, the lower envelope is concave and
    # the upper one convex. Their outward extrema are at the interval endpoints.
    interval_lower = np.minimum(lower[:-1], lower[1:])
    interval_upper = np.maximum(upper[:-1], upper[1:])
    gap = np.maximum(0.0, np.maximum(interval_lower, -interval_upper))
    distance = np.hypot(gap[:, :, 0], gap[:, :, 1])

    contact = parameters[:, -1, None] + discs[:, :, 2]
    chord_error = OBSTACLE_ACCELERATION_BOUND * obs.dt**2 / 8
    radius = (
        COLLISION_SAFETY_FACTOR * np.maximum(contact[:-1], contact[1:])
        + chord_error
        + GUARD_DISTANCE_M
        + 1e-9
    )
    separated = np.isfinite(distance) & np.isfinite(radius) & (distance > radius)
    keep = ~separated.all(axis=0)
    if keep.all():
        return parameters
    return obs.select_obstacles(
        obstacle_id for obstacle_id, retained in zip(obs.obstacle_ids, keep) if retained
    )
