"""Screen obstacle forecasts against the forward-reachable region of the study's point robot."""

import numpy as np


# The published acados point-robot study uses hard acceleration limits of
# +/-2 m/s² per axis. All its analytic disc centre accelerations are below 4 m/s².
MAX_EGO_ACCEL = 2.0
MAX_DISC_ACCEL = 4.0
SAFETY_FACTOR = 1.10  # upstream collision constraint
SOFT_COST_MARGIN = 0.12  # m; retain nearby influences beyond the constraint


def clearance_bounds(obs):
    p = obs.parameters
    discs = p[:, 4:-1].reshape(len(p), -1, 3)
    t = np.arange(len(p)) * obs.dt
    relative = discs[:, :, :2] - (obs.position + t[:, None] * obs.velocity)[:, None, :]
    # During interval i the inertial relative position follows the chord of
    # the two predictions. An admissible ego can depart from its inertial
    # position by at most a_max * t_end²/2 on each coordinate.
    departure = (0.5 * MAX_EGO_ACCEL * t[1:] ** 2)[:, None, None]
    lo = np.minimum(relative[:-1], relative[1:]) - departure
    hi = np.maximum(relative[:-1], relative[1:]) + departure
    outside = np.maximum(0.0, np.maximum(lo, -hi))
    distance = np.sqrt(np.sum(outside * outside, axis=2))
    radii = discs[:, :, 2] + p[:, -1, None]
    clearance = distance - SAFETY_FACTOR * np.maximum(radii[:-1], radii[1:])
    chord_error = MAX_DISC_ACCEL * obs.dt**2 / 8.0
    return clearance.min(axis=0) - chord_error


def prepare(obs):
    """Keep every potentially relevant disc, padding to stable solver sizes."""
    n = len(obs.obstacle_ids)
    if n <= 3:
        return obs.parameters
    bound = clearance_bounds(obs)
    needed = int(np.count_nonzero(bound <= SOFT_COST_MARGIN))
    # Rounding up amortizes native builds. It never removes a flagged disc.
    keep = next(size for size in (3, 6, 12, n) if size >= needed)
    if keep >= n:
        return obs.parameters
    chosen = np.argsort(bound, kind="stable")[:keep]
    return obs.select_obstacles(obs.obstacle_ids[i] for i in sorted(chosen))
