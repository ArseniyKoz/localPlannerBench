"""Adapt the fork's per-knot numerical inputs to the published fixed-normal problem."""

from fractions import Fraction
from functools import partial

import numpy as np

from . import EXTRA_METHOD
from .baselines import METHODS, promotion
from .problem import Case, Obstacle, Tolerances, directions
from .trial import trial


IMPLEMENTATIONS = {**METHODS, EXTRA_METHOD: partial(promotion, two_sided=True)}
EPSILON = Fraction("0.001")
TOLERANCES = Tolerances()


def build_case(obs, inputs, config):
    """Same frozen side of each obstacle for every constraint strategy on a given input."""
    h = config.N
    guide = obs.position + (obs.dt * np.arange(h + 1))[:, None] * obs.velocity
    discs = inputs[:, 4:-1].reshape(h + 1, len(obs.obstacle_ids), 3)
    obstacles = []
    for i, name in enumerate(obs.obstacle_ids):
        centers = discs[:, i, :2]
        obstacles.append(
            Obstacle(
                float(discs[0, i, 2]), centers, directions(guide, centers), name=name
            )
        )
    radius = float(inputs[0, -1])
    return Case(
        f"point-robot/{obs.time_s}",
        obs.dt,
        obs.position,
        obs.velocity,
        inputs[1:, 2:4],
        np.zeros((h, 2)),
        1.0 / (h * (2 * radius) ** 2),
        0.02 / (h * config.robot_max_acc**2),
        config.robot_max_acc,
        config.robot_max_vel,
        radius,
        0.0,
        tuple(obstacles),
    )


class FixedNormalPlanner:
    def __init__(self, name, config):
        self.baseline = name
        self.config = config
        self.solve = IMPLEMENTATIONS[name]
        if (
            config.robot_max_acc <= 0
            or config.robot_max_vel <= 0
            or config.robot_min_acc != -config.robot_max_acc
            or config.robot_min_vel != -config.robot_max_vel
        ):
            raise ValueError(
                "the imported problem requires symmetric positive speed and acceleration bounds"
            )

    @staticmethod
    def validate_input(obs, inputs):
        if not np.array_equal(inputs[:, :2], obs.parameters[:, :2]):
            raise ValueError(
                "fixed-normal MPC uses the observed state; its start metadata is fixed"
            )
        if np.any(inputs[:, -1] != inputs[0, -1]) or np.any(
            inputs[:, 6:-1:3] != inputs[0, 6:-1:3]
        ):
            raise ValueError(
                "the imported disk model requires a constant robot and obstacle radius over each horizon"
            )

    def reset_for_comparison(self):
        # The source builds a fresh problem and proof for each decision.
        pass

    def solve_prepared(self, obs, inputs):
        case = build_case(obs, inputs, self.config)
        row, _, plan = trial(
            case,
            case.rational(),
            self.solve,
            TOLERANCES,
            EPSILON,
            float("inf"),
            obs.seed,
            return_plan=True,
        )
        diagnostics = dict(
            baseline_status=row["method_status"],
            baseline_outcome=row["outcome"],
            conic_U=row["U"],
            conic_L=row["L"],
            conic_gap=row["gap"],
            common_qps=row["common_qps"],
            common_socps=row["common_socps"],
            verification_qps=row["verification_qps"],
            max_exact_pairs=row["max_exact_pairs"],
            conic_first_gap_ms=row["first_gap_ms"],
            conic_checker_ms=row["checker_ms"],
            conic_miss_between_nodes=row["miss_between_nodes"],
        )
        if row["error"] is not None:
            diagnostics["error"] = row["error"]
            return None, None, diagnostics
        return (None if plan is None else plan[0]), plan, diagnostics
