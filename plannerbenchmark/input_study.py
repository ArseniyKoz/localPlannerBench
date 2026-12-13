"""Reproduce the point-robot study in localPlannerBench using native analyticSphere worlds."""

import copy
import hashlib
import math
from pathlib import Path

import numpy as np
import yaml


def linear(x, speed):
    return f"{x:.12g} + ({speed:.12g}) * t"


def moving_disc(rng, family, i, count, lane, start):
    # Spread encounters across the route. Non-interacting traffic still enters the MPC input.
    active = family != "background" and i < (
        max(1, count // 2) if family == "oncoming" else min(count, 2)
    )
    radius = float(rng.uniform(0.16, 0.34))
    direction = float(rng.choice([-1, 1]))
    x = float(rng.uniform(-1.85, 1.85))
    encounter = (x - start) / 1.22 + 0.6
    bound = 0.0
    if not active:
        y = lane + direction * rng.uniform(1.8, 3.7)
        trajectory = [
            linear(x, rng.uniform(-0.65, 0.65)),
            linear(y, rng.uniform(-0.035, 0.035)),
        ]
    elif family == "crossing":
        vy = direction * rng.uniform(0.45, 1.0)
        trajectory = [
            linear(x, rng.uniform(-0.08, 0.08)),
            linear(lane - vy * encounter, vy),
        ]
    elif family == "oncoming":
        vx = -rng.uniform(0.4, 0.85)
        trajectory = [
            linear(x - vx * encounter, vx),
            linear(
                lane + direction * rng.uniform(0.15, 0.65), rng.uniform(-0.07, 0.07)
            ),
        ]
    else:
        amplitude, frequency = (
            float(rng.uniform(0.8, 1.65)),
            float(rng.uniform(0.65, 1.35)),
        )
        phase = math.pi / 2 - frequency * encounter
        trajectory = [
            linear(x, 0.0),
            f"{lane:.12g} + ({direction * amplitude:.12g}) * ca.cos(({frequency:.12g}) * t + ({phase:.12g}))",
        ]
        bound = amplitude * frequency**2 + 1e-8
    return {
        "type": "analyticSphere",
        "dim": 2,
        "geometry": {"radius": radius, "trajectory": trajectory},
    }, bound


def generated_world(template, design, family, count, seed):
    stream = hashlib.sha256(
        f"localPlannerBench/study-1/{family}/{count}/{seed}".encode()
    ).digest()
    rng = np.random.default_rng(int.from_bytes(stream[:8], "big"))
    cfg = copy.deepcopy(template)
    lane, start = float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-3.55, -3.0))
    cfg.update(T=design["steps"], dt=design["dt"], r_body=design["robot_radius"])
    cfg["initState"] = {"q0": [start, lane], "q0dot": [0.0, 0.0]}
    goal = cfg["goal"]["subgoal1"]
    goal.update(
        desired_position=[
            float(rng.uniform(3.0, 3.55)),
            lane + float(rng.uniform(-0.25, 0.25)),
        ],
        epsilon=design["goal_tolerance"],
    )
    cfg["obstacles"], bounds = {}, {}
    cfg.pop("randomObstacles", None)
    for i in range(count):
        name = f"disc_{i:02d}"
        cfg["obstacles"][name], bounds[name] = moving_disc(
            rng, family, i, count, lane, start
        )
    # IDs and slot order carry no information about which obstacles will cross the path.
    order = rng.permutation(list(cfg["obstacles"]))
    cfg["obstacles"] = {
        f"obst{i:02d}": cfg["obstacles"][key] for i, key in enumerate(order)
    }
    return cfg, {f"obst{i:02d}": bounds[key] for i, key in enumerate(order)}


def expand_suite(path, scratch):
    design = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = path.resolve().parent
    native = root / design.get("native_suite", path.name)
    suite = yaml.safe_load(native.read_text(encoding="utf-8"))
    for name, cfg in suite["cases"].items():
        cfg.update(split="native", family=name, origin="native", seed=None)
        cfg["experiment"] = native.parent / cfg["experiment"]
    suite["planner"] = native.parent / suite["planner"]
    suite["replay_directory"] = native.parent / suite["replay_directory"]
    if "native_suite" not in design:
        return suite
    template = yaml.safe_load(
        suite["cases"]["crossing"]["experiment"].read_text(encoding="utf-8")
    )
    for family in design.get("families", ()):
        if family not in ("background", "crossing", "oncoming", "oscillating"):
            raise ValueError(f"unknown encounter family {family}")
        for count in design["obstacle_counts"]:
            for split, seeds in design["seeds"].items():
                for seed in seeds:
                    name = f"{family}-n{count:02d}-s{seed:02d}"
                    if name in suite["cases"] or count < 1:
                        raise ValueError(f"invalid or duplicated study case {name}")
                    scene, bounds = generated_world(
                        template, design, family, count, seed
                    )
                    filename = Path(scratch) / (name + ".yaml")
                    filename.write_bytes(
                        yaml.safe_dump(scene, sort_keys=False).encode("utf-8")
                    )
                    suite["cases"][name] = dict(
                        experiment=filename,
                        split=split,
                        family=family,
                        origin="generated",
                        seed=seed,
                        obstacle_acceleration_bounds_mps2=bounds,
                    )
    for name, cfg in design.get("extra_cases", {}).items():
        if name in suite["cases"] or cfg["split"] not in ("dev", "test"):
            raise ValueError(f"duplicate case or invalid split for {name}")
        suite["cases"][name] = dict(
            experiment=root / cfg["experiment"],
            split=cfg["split"],
            family=cfg.get("family", name),
            seed=cfg.get("seed"),
            origin="custom",
            obstacle_acceleration_bounds_mps2=cfg["obstacle_acceleration_bounds_mps2"],
        )
    return suite


def reference_states(exp):
    """Fixed obstacle-blind reference for paired replay, using the native point-mass dynamics."""
    q, v = exp.initState()
    dt = exp.dt()
    states = np.empty((exp.T(), 4), dtype=np.float64)
    for i in range(exp.T()):
        states[i] = (*q, *v)
        goal = np.asarray(exp.evaluatePrimeGoal(i * dt))
        desired_v = np.clip(goal - q, -1.25, 1.25)
        a = np.clip((desired_v - v) / dt, -1.25, 1.25)
        q, v = q + dt * v + 0.5 * dt**2 * a, v + dt * a
    return states
