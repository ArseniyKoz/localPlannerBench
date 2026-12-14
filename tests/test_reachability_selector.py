import unittest

import numpy as np

from inputs.reachability_selector import prepare
from plannerbenchmark.input_ab import Observation, frozen, prepared_input


def observation(centres, dt=0.1, velocity=(0.0, 0.0), position=(0.0, 0.0)):
    stages, count, _ = centres.shape
    parameters = np.zeros((stages, 5 + 3 * count))
    parameters[:, 2] = 1.0
    parameters[:, -1] = 0.2
    discs = parameters[:, 4:-1].reshape(stages, count, 3)
    discs[:, :, :2] = centres
    discs[:, :, 2] = 0.2
    return Observation(
        0.0,
        dt,
        frozen(position),
        frozen(velocity),
        tuple(f"disc_{i}" for i in range(count)),
        frozen(parameters),
        0,
    )


class ReachabilitySelectorTest(unittest.TestCase):
    def test_preserves_order_and_forecasts_without_an_obstacle_cap(self):
        centres = np.tile(
            [[-0.2, 0.0], [0.0, 8.0], [0.4, 0.0], [0.0, 0.5], [0.5, 0.1]],
            (21, 1, 1),
        )
        obs = observation(centres)
        result = prepared_input(prepare, obs)
        self.assertEqual(result.obstacle_ids, ("disc_0", "disc_2", "disc_3", "disc_4"))
        np.testing.assert_array_equal(
            result.parameters, obs.select_obstacles(result.obstacle_ids).parameters
        )
        self.assertFalse(obs.parameters.flags.writeable)
        self.assertEqual(obs.parameters.shape, (21, 20))

    def test_keeps_disc_reachable_only_after_accelerating(self):
        obs = observation(np.tile([[3.7, 0.0], [8.0, 0.0]], (21, 1, 1)))
        self.assertEqual(prepared_input(prepare, obs).obstacle_ids, ("disc_0",))

    def test_keeps_between_stage_crossing_and_initial_velocity(self):
        obs = observation(
            np.array([[[-1.0, 0.2], [0.0, 2.0]], [[1.9, 0.2], [0.0, 2.0]]]),
            velocity=(8.0, 0.0),
        )
        self.assertEqual(prepared_input(prepare, obs).obstacle_ids, ("disc_0",))

    def test_keeps_contact_with_the_screening_margin(self):
        obs = observation(np.array([[[0.0, 0.653875]], [[0.0, 0.653875]]]))
        self.assertEqual(prepared_input(prepare, obs).obstacle_ids, ("disc_0",))

    def test_buffers_the_obstacle_chord_for_curved_motion(self):
        obs = observation(np.array([[[0.0, 0.84]], [[0.0, 0.84]]]), dt=0.4)
        self.assertEqual(prepared_input(prepare, obs).obstacle_ids, ("disc_0",))

    def test_accepts_an_empty_obstacle_subset(self):
        for centres in (np.empty((2, 0, 2)), np.tile([[6.0, 6.0]], (2, 1, 1))):
            with self.subTest(input_count=centres.shape[1]):
                obs = observation(centres)
                result = prepared_input(prepare, obs)
                self.assertEqual(result.obstacle_ids, ())
                np.testing.assert_array_equal(
                    result.parameters, obs.parameters[:, [0, 1, 2, 3, -1]]
                )

    def test_retains_full_input_when_there_is_no_interval(self):
        obs = observation(np.array([[[8.0, 8.0]]]))
        self.assertEqual(prepared_input(prepare, obs).obstacle_ids, obs.obstacle_ids)

    def test_retains_full_input_when_timestep_is_invalid(self):
        obs = observation(np.tile([[8.0, 8.0]], (2, 1, 1)), dt=float("nan"))
        self.assertEqual(prepared_input(prepare, obs).obstacle_ids, obs.obstacle_ids)


if __name__ == "__main__":
    unittest.main()
