from dataclasses import replace

import numpy as np

from inputs.reach_screen import (
    MAX_EGO_ACCEL,
    NEAR_SECONDS,
    SAFETY_FACTOR,
    SOFT_COST_MARGIN,
    interval_scores,
    prepare,
)
from plannerbenchmark.input_ab import MPCInput, Observation


def observation(centres, dt=0.1, velocity=(0.0, 0.0)):
    stages, count, _ = centres.shape
    discs = np.concatenate((centres, np.full((stages, count, 1), 0.22)), axis=2)
    parameters = np.column_stack(
        (np.zeros((stages, 4)), discs.reshape(stages, -1), np.full(stages, 0.24))
    )
    return Observation(
        1.0,
        dt,
        np.zeros(2),
        np.asarray(velocity),
        tuple(f"d{i}" for i in range(count)),
        parameters,
        42,
    )


def test_swept_encounter_preserves_the_full_world():
    centres = np.full((12, 20, 2), 20.0)
    centres[:, :7, 0] = ((np.arange(12) - 9.5) * 3.0)[:, None]
    centres[:, :7, 1] = 0.0
    obs = observation(centres)
    assert prepare(obs) is obs.parameters


def test_clear_dense_world_passes_an_empty_model_after_initialization():
    obs = observation(np.full((21, 20, 2), 8.0))
    assert prepare(replace(obs, time_s=0.0)) is obs.parameters
    reduced = prepare(obs)
    assert isinstance(reduced, MPCInput) and reduced.obstacle_ids == ()
    np.testing.assert_array_equal(reduced.parameters[:, :4], obs.parameters[:, :4])
    np.testing.assert_array_equal(reduced.parameters[:, -1], obs.parameters[:, -1])
    assert reduced.parameters.shape == (21, 5)


def test_crowded_and_small_worlds_return_the_original_input():
    for count in (1, 3, 4, 10, 20):
        obs = observation(np.zeros((4, count, 2)))
        assert prepare(obs) is obs.parameters


def test_longer_corridor_considers_the_goal_and_ignores_distant_lanes():
    centres = np.broadcast_to(np.array([[2.2, 0], [0, 3.5]]), (21, 2, 2))
    obs = observation(centres)
    obs.parameters[:, 2] = 3.0
    scores = interval_scores(obs).min(axis=0)
    assert scores[0] <= SOFT_COST_MARGIN < scores[1]


def test_near_bound_covers_sampled_accelerated_robot_motion():
    rng = np.random.default_rng(2026)
    centres = rng.uniform(-5.0, 5.0, (1, 14, 2)) + np.arange(21)[
        :, None, None
    ] * rng.uniform(-0.15, 0.15, (1, 14, 2))
    obs = observation(centres, velocity=(1.1, -0.5))
    bounds = interval_scores(obs)
    for _ in range(12):
        q, v = obs.position.copy(), obs.velocity.copy()
        steps = round(NEAR_SECONDS / obs.dt)
        for i, a in enumerate(rng.uniform(-MAX_EGO_ACCEL, MAX_EGO_ACCEL, (steps, 2))):
            s = np.linspace(0.0, 1.0, 11)[:, None]
            t = s * obs.dt
            ego = q + t * v + 0.5 * t * t * a
            moving = centres[i] + s[:, :, None] * (centres[i + 1] - centres[i])
            clearance = np.linalg.norm(
                moving - ego[:, None, :], axis=2
            ) - SAFETY_FACTOR * (0.22 + 0.24)
            assert np.all(bounds[i] <= clearance.min(axis=0) + 1e-10)
            q, v = q + obs.dt * v + 0.5 * obs.dt**2 * a, v + obs.dt * a
