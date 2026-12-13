"""Versioned input format. The input values of the benchmark are binary64."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np

def array(value, name, shape):
    raw = np.asanyarray(value)
    if np.ma.isMaskedArray(raw) and np.ma.getmaskarray(raw).any():
        raise ValueError(f"{name}: masked components")
    if np.iscomplexobj(raw) or (raw.dtype == object and any(np.iscomplexobj(x) for x in raw.flat)):
        raise ValueError(f"{name}: expected real values")
    a = np.asarray(raw, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite array of shape {shape}")
    return a


def rational_array(value):
    a = np.asarray(value)
    return np.array([Fraction(float(x)) for x in a.flat], dtype=object).reshape(a.shape)


@dataclass(frozen=True)
class Tolerances:
    clearance: Fraction = Fraction("1e-7")  # metres
    speed: Fraction = Fraction("1e-7")      # m/s, per coordinate
    accel: Fraction = Fraction("1e-7")      # m/s², per coordinate


@dataclass(frozen=True)
class Obstacle:
    radius: float
    centers: np.ndarray
    normals: np.ndarray
    start: int = 0  # first observed knot in the prediction window
    name: str = ""
    wall: bool = False  # an inward unit normal defines a static half-plane

    def pieces(self):
        """One constraint per observed interval, or at a lone observed knot."""
        for i, normal in enumerate(self.normals):
            end = self.centers[i + 1] if i + 1 < len(self.centers) else None
            yield self.start + i, normal, self.centers[i], end


@dataclass(frozen=True)
class Case:
    id: str
    dt: float
    p0: np.ndarray
    v0: np.ndarray
    reference: np.ndarray
    accel_reference: np.ndarray
    position_weight: float
    accel_weight: float
    max_accel: float
    max_speed: float
    robot_radius: float
    margin: float
    obstacles: tuple[Obstacle, ...]
    tolerances: Tolerances = Tolerances()
    epsilon: Fraction | None = None
    deadline_ms: float | None = None

    @property
    def horizon(self):
        return len(self.reference)

    def executed_stage_cost(self, position, acceleration):
        """Undo horizon averaging when accumulating the cost of one executed action."""
        dp = position - self.reference[0]
        da = acceleration - self.accel_reference[0]
        return float(self.horizon * (self.position_weight * (dp @ dp) + self.accel_weight * (da @ da)))

    def collision_pieces(self):
        """Flatten in exactly the order used by emit().violations and Model.pairs."""
        for obstacle in self.obstacles:
            for k, normal, start, end in obstacle.pieces():
                yield obstacle, k, normal, start, end

    def rational(self):
        scalars = ("dt", "position_weight", "accel_weight", "max_accel", "max_speed",
                   "robot_radius", "margin")
        values = {name: Fraction(getattr(self, name)) for name in scalars}
        for name in ("p0", "v0", "reference", "accel_reference"):
            values[name] = rational_array(getattr(self, name))
        obstacles = tuple(replace(o, radius=Fraction(o.radius), centers=rational_array(o.centers),
                                  normals=rational_array(o.normals)) for o in self.obstacles)
        return replace(self, obstacles=obstacles, **values)


def directions(guide, centers):
    rel = guide - centers
    if len(rel) == 1:
        nearest = rel.copy()
    else:
        delta = np.diff(rel, axis=0)
        den = np.sum(delta**2, axis=1)
        t = np.divide(-np.sum(rel[:-1] * delta, axis=1), den, out=np.zeros_like(den), where=den > 0)
        nearest = rel[:-1] + np.clip(t, 0.0, 1.0)[:, None] * delta
        nearest = np.where(np.linalg.norm(nearest, axis=1)[:, None] > 1e-10, nearest, rel[:-1])
    length = np.linalg.norm(nearest, axis=1)
    nearest[length <= 1e-10] = (1.0, 0.0)
    return (1 - 4 * np.finfo(float).eps) * nearest / np.linalg.norm(nearest, axis=1)[:, None]
