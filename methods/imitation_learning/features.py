"""One observation-only feature row per disc, in the original slot order."""

import numpy as np


FEATURE_NAMES = (
    "along_goal",
    "across_goal",
    "distance",
    "clearance_now",
    "disc_radius",
    "robot_radius",
    "goal_distance",
    "disc_goal_distance",
    "ego_speed_along",
    "ego_speed_across",
    "relative_speed_along",
    "relative_speed_across",
    "closing_speed",
    "inertial_clearance",
    "inertial_closest_time",
    "goal_path_clearance",
    "goal_path_closest_time",
    "obstacle_count",
    "nearby_count",
    "inertial_rank",
)


def discs(obs):
    p = obs.parameters
    return p[:, 4:-1].reshape(len(p), len(obs.obstacle_ids), 3)


def extract_features(obs):
    if not obs.obstacle_ids:
        return np.empty((0, len(FEATURE_NAMES)))

    forecast = discs(obs)
    goal = obs.parameters[0, 2:4] - obs.position
    goal_distance = np.linalg.norm(goal)
    along = goal / goal_distance if goal_distance > 1e-9 else np.array([1.0, 0.0])
    across = along[::-1] * [-1.0, 1.0]
    relative = forecast[:, :, :2] - obs.position
    now = relative[0]
    distance = np.linalg.norm(now, axis=1)
    radius = forecast[:, :, 2] + obs.parameters[:, -1, None]
    clearance_now = distance - radius[0]
    time = np.arange(len(forecast)) * obs.dt
    inertial = relative - time[:, None, None] * obs.velocity
    inertial_clearance = np.linalg.norm(inertial, axis=2) - radius
    nominal_speed = max(0.75, obs.velocity @ along)
    nominal = np.minimum(time * nominal_speed, goal_distance)[:, None] * along
    goal_clearance = np.linalg.norm(relative - nominal[:, None, :], axis=2) - radius
    relative_v = (relative[1] - now) / obs.dt - obs.velocity
    closing = -np.einsum("ij,ij->i", now, relative_v) / np.maximum(distance, 1e-9)
    min_inertial = inertial_clearance.min(axis=0)
    # Count strictly closer discs so equal clearances are independent of slot order.
    rank = (min_inertial[:, None] > min_inertial[None, :]).sum(axis=1)
    count = len(now)
    return np.column_stack(
        (
            now @ along,
            now @ across,
            distance,
            clearance_now,
            forecast[0, :, 2],
            np.full(count, obs.parameters[0, -1]),
            np.full(count, goal_distance),
            np.linalg.norm(now - goal, axis=1),
            np.full(count, obs.velocity @ along),
            np.full(count, obs.velocity @ across),
            relative_v @ along,
            relative_v @ across,
            closing,
            min_inertial,
            time[inertial_clearance.argmin(axis=0)],
            goal_clearance.min(axis=0),
            time[goal_clearance.argmin(axis=0)],
            np.full(count, count),
            np.full(count, np.count_nonzero(clearance_now < 2.0)),
            rank / max(1, count - 1),
        )
    )


def probabilities(features, mean, scale, layers):
    values = (features - mean) / scale
    for weights, bias in layers[:-1]:
        values = np.maximum(0.0, values @ weights + bias)
    weights, bias = layers[-1]
    logits = (values @ weights + bias).ravel()
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
