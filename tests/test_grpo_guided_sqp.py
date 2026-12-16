"""Budget, geometry and restart invariants without running acados."""

import unittest
from types import SimpleNamespace
import numpy as np
from inputs.grpo_guided_sqp import BASIS, finish, ACTOR, choose, shifted, prepare, solve


class Fake:
    def __init__(self):
        self.budgets = []
        self.data = {}
        self.cleared = False

    def reset(self):
        self.cleared = True

    def store_iterate_to_flat_obj(self):
        return SimpleNamespace(
            **{k: np.ones(100) for k in ("x", "u", "pi", "lam", "sl", "su", "z")}
        )

    def load_iterate_from_flat_obj(self, it):
        assert self.cleared and all(np.all(v == 0.0) for v in vars(it).values())

    def constraints_set(self, k, f, x):
        self.data[f] = x

    def set_flat(self, f, x):
        self.data[f] = x

    def options_set(self, k, v):
        if k == "max_iter":
            self.budgets.append(v)

    def solve(self):
        return 2

    def get_stats(self, k):
        return self.budgets[-1] if k == "sqp_iter" else 0.001


class TestCorrection(unittest.TestCase):
    def setUp(self):
        self.obs = SimpleNamespace(
            position=np.array([1.0, 2.0]),
            velocity=np.array([0.5, -0.5]),
            parameters=np.ones((21, 35)),
        )
        self.u = np.ones((20, 2)) * 0.3

    def test_actor_is_connected(self):
        self.obs.dt = 0.1
        self.obs.obstacle_ids = tuple(range(10))
        self.assertIs(prepare(self.obs), self.obs.parameters)
        self.assertIs(prepare.acados_policy, solve)
        mode, alpha, knots = choose(ACTOR, np.zeros(45))
        self.assertIn(mode, range(3))
        self.assertIn(alpha, range(4))
        self.assertEqual(knots.shape, (6,))
        self.assertTrue(np.isfinite(knots).all())

    def test_roll(self):
        u = np.arange(40).reshape(20, 2)
        np.testing.assert_array_equal(shifted(u)[:-1], u[1:])
        np.testing.assert_array_equal(shifted(u)[-1], u[-1])
        np.testing.assert_array_equal(shifted(None), np.zeros_like(u))

    def test_knots(self):
        np.testing.assert_array_equal(BASIS[[0, 10, 19]], np.eye(3))
        np.testing.assert_allclose(BASIS.sum(1), 1.0)

    def test_reset(self):
        q = Fake()
        finish(q, self.obs, self.u, 2, 2, np.zeros(6))
        self.assertTrue(q.cleared)
        np.testing.assert_array_equal(q.data["u"], np.zeros(40))
        np.testing.assert_array_equal(q.data["x"][:4], [1.0, 2.0, 0.5, -0.5])
        np.testing.assert_allclose(q.data["x"][-4:], [2.0, 1.0, 0.5, -0.5])
        np.testing.assert_array_equal(q.data["p"], self.obs.parameters.ravel())

    def test_local_keeps_previous(self):
        q = Fake()
        finish(q, self.obs, self.u, 1, 1, np.zeros(6))
        self.assertFalse(q.cleared)
        np.testing.assert_array_equal(q.data["u"], self.u.ravel())

    def test_budget(self):
        for mode in range(3):
            for a in range(4):
                q = Fake()
                st, k, _ = finish(q, self.obs, self.u, mode, a, np.ones(6))
                self.assertEqual(st, 2)
                self.assertEqual(3 + k, 40)
                self.assertEqual(3 + sum(q.budgets), 40)
                if mode == 0:
                    self.assertFalse(q.data)
                    self.assertFalse(q.cleared)


if __name__ == "__main__":
    unittest.main()
