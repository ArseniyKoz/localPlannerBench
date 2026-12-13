"""Numerical input plug-ins and scoring for the upstream 2-D point-mass MPC."""

import hashlib
import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def frozen(array):
    """Detach from world and solver storage. A bytes-backed view stays read-only."""
    data = np.asarray(array, dtype=np.float64)
    return np.frombuffer(data.tobytes(), dtype=np.float64).reshape(data.shape)


@dataclass(frozen=True)
class MPCInput:
    """IDs in solver column order and their per-stage parameters."""

    obstacle_ids: tuple
    parameters: np.ndarray


@dataclass(frozen=True)
class Observation:
    time_s: float
    dt: float
    position: np.ndarray
    velocity: np.ndarray
    obstacle_ids: tuple
    parameters: np.ndarray
    seed: int

    def select_obstacles(self, ids):
        ids = tuple(ids)
        _check_ids(ids, self.obstacle_ids)
        slots = {name: i for i, name in enumerate(self.obstacle_ids)}
        cols = list(range(4))
        for name in ids:
            first = 4 + 3 * slots[name]
            cols.extend(range(first, first + 3))
        cols.append(self.parameters.shape[1] - 1)
        return MPCInput(ids, self.parameters[:, cols])


def _check_ids(ids, world):
    if any(not isinstance(i, str) or i not in world for i in ids) or len(
        set(ids)
    ) != len(ids):
        raise ValueError(
            "obstacle IDs must be distinct IDs from the current observation"
        )


def identity(obs):
    return obs.parameters


def load_preparer(spec):
    module, sep, function = spec.rpartition(":")
    if not sep or not module or not function.isidentifier():
        raise ValueError(
            "use module:callable or path/to/file.py:callable for the input preparer"
        )
    if module.endswith(".py"):
        path = Path(module).resolve(strict=True)
        name = "input_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
        package = importlib.util.spec_from_file_location(name, str(path))
        target = importlib.util.module_from_spec(package)
        sys.modules[name] = target
        package.loader.exec_module(target)
    else:
        target = importlib.import_module(module)
    preparer = getattr(target, function, None)
    if not callable(preparer):
        raise ValueError(f"{spec} is not callable")
    return preparer


def prepared_input(preparer, observation):
    """Materialization and validation belong to the input timer in both arms."""
    result = preparer(observation)
    ids = observation.obstacle_ids
    if isinstance(result, MPCInput):
        ids = tuple(result.obstacle_ids)
        _check_ids(ids, observation.obstacle_ids)
        result = result.parameters
    if np.ma.isMaskedArray(result) and np.ma.getmaskarray(result).any():
        raise ValueError("MPC input contains masked parameters")
    result = np.asarray(result)
    shape = (len(observation.parameters), 5 + 3 * len(ids))
    if result.shape != shape or result.dtype.kind not in "iuf":
        raise ValueError(f"expected a real parameter matrix of shape {shape}")
    result = np.array(result, dtype=np.float64, order="C", copy=True)
    if (
        not np.isfinite(result).all()
        or np.any(result[:, -1] <= 0)
        or np.any(result[:, 6:-1:3] < 0)
    ):
        raise ValueError("MPC input has nonfinite entries or invalid radii")
    return MPCInput(ids, result)


def prepare(preparer, observation):
    return prepared_input(preparer, observation).parameters


class Scene:
    """Immutable original forecasts and independent geometric evaluation on the native scene."""

    def __init__(self, exp, planner_config, bounds, steps, seed=0):
        if exp.envName() != "point-robot-acc-v0" or exp.n() != 2:
            raise ValueError("this protocol uses point-robot-acc-v0")
        self.dt, self.horizon = exp.dt(), planner_config.N
        self.steps = steps
        self.seed = seed
        self.obstacles = tuple(exp.obstacles())
        self.ids = tuple(o.name() for o in self.obstacles)
        if not self.obstacles or set(bounds) != set(self.ids):
            raise ValueError(
                "specify one true centre acceleration bound per obstacle ID"
            )
        self.bounds = np.array([bounds[name] for name in self.ids], dtype=float)
        self.radii = np.array([o.radius() for o in self.obstacles], dtype=float)
        self.body = exp.rBody()
        if (
            not np.isfinite(self.bounds).all()
            or np.any(self.bounds < 0)
            or not np.isfinite(self.radii).all()
            or np.any(self.radii < 0)
            or self.body <= 0
        ):
            raise ValueError("invalid physical radius or acceleration bound")
        if not 0 < steps <= exp.T() or self.horizon < 1 or self.dt <= 0:
            raise ValueError("invalid horizon, case duration or simulation step")

        # A chord error <= |a_rel| * h^2/8 bounds the continuous clearance.
        # Choose a grid for an interval width of 0.0001 m at the configured input bounds.
        max_u = np.sqrt(2.0) * max(
            abs(planner_config.robot_min_acc), abs(planner_config.robot_max_acc)
        )
        self.substeps = max(
            1,
            int(np.ceil(self.dt * np.sqrt((max_u + max(self.bounds)) / (4 * 0.0001)))),
        )
        times = np.arange((steps + self.horizon - 1) * self.substeps + 1) * (
            self.dt / self.substeps
        )
        self.centres = np.stack(
            [[o.position(t=float(t)) for o in self.obstacles] for t in times]
        )
        knots = self.centres[:: self.substeps]
        params = np.empty((len(knots), 5 + 3 * len(self.ids)))
        params[:, :2] = exp.initState()[0]
        params[:, 2:4] = [exp.evaluatePrimeGoal(k * self.dt) for k in range(len(knots))]
        circles = params[:, 4:-1].reshape(len(knots), len(self.ids), 3)
        circles[:, :, :2] = knots
        circles[:, :, 2] = self.radii
        params[:, -1] = self.body
        if not np.isfinite(params).all() or not np.isfinite(self.centres).all():
            raise ValueError("scene contains nonfinite forecasts")
        self.params = frozen(params)
        self.sub_times = (np.arange(self.substeps + 1) * self.dt / self.substeps)[
            None, :, None
        ]

    def observation(self, k, q, v):
        return Observation(
            k * self.dt,
            self.dt,
            frozen(q),
            frozen(v),
            self.ids,
            self.params[k : k + self.horizon + 1],
            (self.seed + k) % (1 << 64),
        )

    def evaluate(self, k, q, v, controls, objective):
        """Check the returned accelerations against every original moving disc."""
        dt, h, sub = self.dt, self.horizon, self.substeps
        controls = np.asarray(controls, dtype=float)
        if controls.shape != (h, 2) or not np.isfinite(controls).all():
            raise ValueError(
                "the MPC did not return a finite full-horizon acceleration plan"
            )
        velocities = np.vstack((v, v + np.cumsum(dt * controls, axis=0)))
        positions = np.vstack(
            (q, q + np.cumsum(dt * velocities[:-1] + 0.5 * dt**2 * controls, axis=0))
        )
        t = self.sub_times
        path = (
            positions[:-1, None, :]
            + velocities[:-1, None, :] * t
            + 0.5 * controls[:, None, :] * t**2
        )
        centers = self.centres[k * sub : (k + h) * sub + 1]
        center_index = np.arange(h)[:, None] * sub + np.arange(sub + 1)
        relative = path[:, :, None, :] - centers[center_index]
        first, last = relative[:, :-1], relative[:, 1:]
        delta = last - first
        norm2 = np.sum(delta**2, axis=-1)
        closest = np.divide(
            -np.sum(first * delta, axis=-1),
            norm2,
            out=np.zeros_like(norm2),
            where=norm2 > 0,
        )
        chord = np.linalg.norm(
            first + np.clip(closest, 0.0, 1.0)[..., None] * delta, axis=-1
        )
        radius = self.radii + self.body
        error = (
            (np.linalg.norm(controls, axis=1)[:, None, None] + self.bounds)
            * (dt / sub) ** 2
            / 8
        )
        lower = np.maximum(0.0, chord - error) - radius
        upper = (
            np.minimum(
                chord + error,
                np.minimum(
                    np.linalg.norm(first, axis=-1), np.linalg.norm(last, axis=-1)
                ),
            )
            - radius
        )
        raw = self.params[k : k + h + 1]
        cost, first_cost, next_terminal = objective(
            positions, velocities, controls, raw, dt
        )
        if not np.isfinite((cost, first_cost, next_terminal)).all() or not (
            np.isfinite(lower).all() and np.isfinite(upper).all()
        ):
            raise ValueError("nonfinite common-scene objective")
        return dict(
            raw_nominal_cost=cost,
            first_stage_cost=first_cost,
            next_terminal_cost=next_terminal,
            plan_clearance_lower_m=float(lower.min()) - 1e-10,
            plan_clearance_upper_m=float(upper.min()) + 1e-10,
            step_clearance_lower_m=float(lower[0].min()) - 1e-10,
            step_clearance_upper_m=float(upper[0].min()) + 1e-10,
        )


def common_objective(exp, config):
    """Use the authors' symbolic cost on the original parameters for *both* returned plans."""
    import casadi as ca
    from plannerbenchmark.planner.acadosMpc.models.pointMassModel import (
        acados_point_mass_model,
    )

    model = acados_point_mass_model(config, exp)
    stage = ca.Function(
        "ab_stage", [model.x, model.u, model.p], [model.cost_expr_ext_cost]
    )
    terminal = ca.Function(
        "ab_terminal", [model.x, model.p], [model.cost_expr_ext_cost_e]
    )

    def evaluate(positions, velocities, controls, raw, dt):
        states = np.hstack((positions, velocities))
        running = np.asarray(stage(states[:-1].T, controls.T, raw[:-1].T)).ravel()
        return (
            float(dt * running.sum() + float(terminal(states[-1], raw[-1]))),
            float(dt * running[0]),
            float(terminal(states[1], raw[1])),
        )

    return evaluate
