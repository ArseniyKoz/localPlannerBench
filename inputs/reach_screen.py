"""Screen near-term reachable space and longer-term inertial/goal-directed corridors."""

import numpy as np


# The published acados point-robot study uses hard acceleration limits of
# +/-2 m/s² per axis. All its analytic disc centre accelerations are below 4 m/s².
MAX_EGO_ACCEL = 2.0
MAX_DISC_ACCEL = 4.0
SAFETY_FACTOR = 1.10  # upstream collision constraint
SOFT_COST_MARGIN = 0.12  # m; retain nearby influences beyond the constraint
NEAR_SECONDS = 0.6
GOAL_SPEED = 1.5  # m/s
DISTANT_DRIFT = 0.20  # m/s of additional corridor width beyond the near window


def interval_scores(obs):
    p = obs.parameters
    discs = p[:, 4:-1].reshape(len(p), -1, 3)
    t = np.arange(len(p)) * obs.dt
    relative = discs[:, :, :2] - (obs.position + t[:, None] * obs.velocity)[:, None, :]

    goal_vector = p[0, 2:4] - obs.position
    dist = np.linalg.norm(goal_vector)
    desired_v = goal_vector * (
        min(GOAL_SPEED, np.sqrt(2 * MAX_EGO_ACCEL * dist)) / max(dist, 1e-12)
    )
    dv = desired_v - obs.velocity
    tau = np.minimum(t[:, None], np.abs(dv) / MAX_EGO_ACCEL)
    # Displacement from the inertial path for a bounded acceleration towards desired_v.
    goal_shift = np.sign(dv) * MAX_EGO_ACCEL * tau * (t[:, None] - 0.5 * tau)
    left = relative - np.maximum(0, goal_shift)[:, None, :]
    right = relative - np.minimum(0, goal_shift)[:, None, :]

    # The first window bounds any admissible acceleration. Farther away the
    # width is a heuristic around the two nominal paths, not a safety certificate.
    end = t[1:]
    departure = 0.5 * MAX_EGO_ACCEL * np.minimum(end, NEAR_SECONDS) ** 2
    departure += DISTANT_DRIFT * np.maximum(0, end - NEAR_SECONDS)
    lo = np.minimum(left[:-1], left[1:]) - departure[:, None, None]
    hi = np.maximum(right[:-1], right[1:]) + departure[:, None, None]
    outside = np.maximum(0.0, np.maximum(lo, -hi))
    distance = np.sqrt(np.sum(outside * outside, axis=2))
    radii = discs[:, :, 2] + p[:, -1, None]
    clearance = distance - SAFETY_FACTOR * np.maximum(radii[:-1], radii[1:])
    chord_error = MAX_DISC_ACCEL * obs.dt**2 / 8.0
    return clearance - chord_error


def prepare(obs):
    """Keep forecast threats, reverting to the full input for close multi-disc encounters."""
    n = len(obs.obstacle_ids)
    if n <= 4:
        return obs.parameters
    scores = interval_scores(obs)
    near_steps = max(1, int(np.ceil(NEAR_SECONDS / obs.dt - 1e-12)))
    if np.count_nonzero(scores[:near_steps].min(axis=0) <= SOFT_COST_MARGIN) >= 2:
        return obs.parameters
    bound = scores.min(axis=0)
    needed = int(np.count_nonzero(bound <= SOFT_COST_MARGIN))
    # Rounding up amortizes native builds. It never removes a flagged disc.
    keep = next(size for size in (3, 6, 12, n) if size >= needed)
    if keep >= n:
        return obs.parameters
    chosen = np.argsort(bound, kind="stable")[:keep]
    return obs.select_obstacles(obs.obstacle_ids[i] for i in sorted(chosen))
