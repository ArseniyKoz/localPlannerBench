import numpy as np

from inputs.reach_screen import MAX_EGO_ACCEL, SAFETY_FACTOR, clearance_bounds, prepare
from plannerbenchmark.input_ab import MPCInput, Observation


def observation(centres, dt=0.1, velocity=(0.0, 0.0)):
    stages, count, _ = centres.shape
    discs = np.concatenate((centres, np.full((stages, count, 1), 0.22)), axis=2)
    parameters = np.column_stack(
        (np.zeros((stages, 4)), discs.reshape(stages, -1), np.full(stages, 0.24))
    )
    return Observation(
        0.0,
        dt,
        np.zeros(2),
        np.asarray(velocity),
        tuple(f"d{i}" for i in range(count)),
        parameters,
        42,
    )


def test_swept_encounter_and_all_flagged_discs_are_retained():
    centres = np.full((2, 20, 2), 20.0)
    centres[0, :7] = [-1.0, 0.0]
    centres[1, :7] = [1.0, 0.0]
    obs = observation(centres)
    reduced = prepare(obs)
    assert isinstance(reduced, MPCInput)
    assert len(reduced.obstacle_ids) == 12
    assert set(obs.obstacle_ids[:7]) <= set(reduced.obstacle_ids)
    assert reduced.obstacle_ids == tuple(
        i for i in obs.obstacle_ids if i in reduced.obstacle_ids
    )


def test_crowded_and_small_worlds_return_the_original_input():
    for count in (1, 3, 10, 20):
        obs = observation(np.zeros((4, count, 2)))
        assert prepare(obs) is obs.parameters


def test_bound_covers_sampled_accelerated_robot_motion():
    rng = np.random.default_rng(2026)
    centres = rng.uniform(-5.0, 5.0, (1, 14, 2)) + np.arange(21)[
        :, None, None
    ] * rng.uniform(-0.15, 0.15, (1, 14, 2))
    obs = observation(centres, velocity=(1.1, -0.5))
    bounds = clearance_bounds(obs)
    for _ in range(12):
        q, v = obs.position.copy(), obs.velocity.copy()
        observed_min = np.full(14, np.inf)
        for i, a in enumerate(rng.uniform(-MAX_EGO_ACCEL, MAX_EGO_ACCEL, (20, 2))):
            s = np.linspace(0.0, 1.0, 11)[:, None]
            t = s * obs.dt
            ego = q + t * v + 0.5 * t * t * a
            moving = centres[i] + s[:, :, None] * (centres[i + 1] - centres[i])
            clearance = np.linalg.norm(
                moving - ego[:, None, :], axis=2
            ) - SAFETY_FACTOR * (0.22 + 0.24)
            observed_min = np.minimum(observed_min, clearance.min(axis=0))
            q, v = q + obs.dt * v + 0.5 * obs.dt**2 * a, v + obs.dt * a
        assert np.all(bounds <= observed_min + 1e-10)
