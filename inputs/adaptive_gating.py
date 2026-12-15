"""Choose Full MPC or the closest-approach-three input from the current forecast."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ARTIFACTS = Path(__file__).resolve().parents[1] / "methods/adaptive_gating"
HEURISTIC_CLEARANCE_M = 0.5
FEATURES = (
    "count", "current_clearance", "fourth_clearance", "third_fourth_gap",
    "close_count", "max_closing_speed", "goal_corridor_count", "ego_speed",
    "goal_distance",
)


def describe(obs):
    p = obs.parameters
    discs = p[:, 4:-1].reshape(len(p), len(obs.obstacle_ids), 3)
    t = np.arange(len(p)) * obs.dt
    relative = discs[:, :, :2] - obs.position
    radii = discs[:, :, 2] + p[:, -1, None]
    distances = np.linalg.norm(relative - t[:, None, None] * obs.velocity, axis=2)
    clearance = (distances - radii).min(axis=0)
    order = np.argsort(clearance, kind="stable")
    return discs, relative, radii, clearance, order


def feature_row(obs, forecast):
    discs, relative, radii, clearance, order = forecast
    now = relative[0]
    distance = np.linalg.norm(now, axis=1)
    relative_velocity = (discs[1, :, :2] - discs[0, :, :2]) / obs.dt - obs.velocity
    closing = -np.einsum("ij,ij->i", now, relative_velocity) / np.maximum(distance, 1e-9)
    goal = obs.parameters[0, 2:4] - obs.position
    fraction = np.clip((now @ goal) / max(float(goal @ goal), 1e-18), 0.0, 1.0)
    corridor = np.linalg.norm(now - fraction[:, None] * goal, axis=1) - radii[0]
    return np.array([
        len(order), np.min(distance - radii[0]), clearance[order[3]],
        clearance[order[3]] - clearance[order[2]], np.count_nonzero(clearance < 0.5),
        closing.max(), np.count_nonzero(corridor < 0.5), np.linalg.norm(obs.velocity),
        np.linalg.norm(goal),
    ])


def reduced_input(obs, order):
    return obs.select_obstacles(obs.obstacle_ids[i] for i in sorted(order[:3]))


def prepare_heuristic(obs):
    if len(obs.obstacle_ids) <= 3:
        return obs.parameters
    _, _, _, clearance, order = describe(obs)
    if clearance[order[3]] <= HEURISTIC_CLEARANCE_M:
        return obs.parameters
    return reduced_input(obs, order)


@lru_cache(maxsize=1)
def model():
    config = json.loads((ARTIFACTS / "model.json").read_text(encoding="utf-8"))
    if tuple(config["features"]) != FEATURES:
        raise ValueError("adaptive gating feature schema does not match the model")
    return (*(np.asarray(config[key]) for key in ("mean", "scale", "weights")),
            config["intercept"])


def risk(features, parameters):
    mean, scale, weights, intercept = parameters
    logit = (features - mean) / scale @ weights + intercept
    return np.exp(-np.logaddexp(0.0, -logit))


def gated_input(obs, threshold):
    forecast = describe(obs)
    if risk(feature_row(obs, forecast), model()) >= threshold:
        return obs.parameters
    return reduced_input(obs, forecast[-1])


@lru_cache(maxsize=1)
def selected_threshold():
    return json.loads((ARTIFACTS / "policy.json").read_text(encoding="utf-8"))["threshold"]


def prepare(obs):
    if len(obs.obstacle_ids) <= 3:
        return obs.parameters
    return gated_input(obs, selected_threshold())
