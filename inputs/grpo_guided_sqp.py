"""GRPO-Guided SQP (seed 42, 6000 training scenes) for the fork's acados candidate hook."""

from pathlib import Path
import numpy as np

WEIGHTS = Path(__file__).with_suffix(".npz")
with np.load(WEIGHTS, allow_pickle=False) as data:
    ACTOR = dict(data)


def prepare(obs):
    """Keep every obstacle. Solver integration is required for this method."""
    if obs.dt != 0.1 or len(obs.parameters) != 21 or not obs.obstacle_ids:
        raise ValueError("Expected 20 intervals of 0.1 s and at least one obstacle")
    return obs.parameters


def shifted(prev):
    return np.zeros((20, 2)) if prev is None else np.vstack((prev[1:], prev[-1]))


def features(obs, prev):
    u = shifted(prev)
    dt = obs.dt
    p = obs.parameters
    v = obs.velocity
    goal = p[0, 2:4] - obs.position
    t = np.arange(21)[:, None] * dt
    coast = t * v
    path = coast.copy()
    path[1:] += dt**2 * (u.cumsum(0) - 0.5 * u).cumsum(0)
    discs = p[:, 4:-1].reshape(21, -1, 3)
    rel = discs[:, :, :2] - obs.position
    radius = discs[:, :, 2] + p[:, -1, None]
    off = rel - path[:, None, :]
    gap = np.sqrt((off**2).sum(2)) - radius
    i, j = divmod(int(gap.argmin()), gap.shape[1])
    other = np.sqrt(((rel - coast[:, None, :]) ** 2).sum(2)) - radius
    return np.array(
        [
            prev is None,
            gap.shape[1] / 20,
            *v / 2,
            *goal / 6,
            *u[0] / 2,
            *u[-1] / 2,
            *u.mean(0) / 2,
            abs(u).mean(),
            gap[0].min(),
            gap[:6].min(),
            gap[6:13].min(),
            gap[13:].min(),
            gap[i, j],
            other.min(),
            i / 20,
            *off[i, j],
            *(rel[-1, j] - rel[0, j]) / 2,
            (gap.min(0) < 0.35).sum() / 4,
            (gap.min(0) < 1).sum() / 6,
        ],
        dtype=np.float32,
    )


def initialize(q, x0, p, u):
    q.constraints_set(0, "lbx", x0)
    q.constraints_set(0, "ubx", x0)
    q.set_flat("p", np.ascontiguousarray(p, dtype=float).ravel())
    v = x0[2:] + 0.1 * u.cumsum(0)
    x = np.empty((21, 4))
    x[0] = x0
    x[1:, :2] = x0[:2] + 0.1 * (v - 0.05 * u).cumsum(0)
    x[1:, 2:] = v
    q.set_flat("x", x.ravel())
    q.set_flat("u", u.ravel())


def residual_features(q):
    r = np.log10(np.clip(q.get_residuals().ravel(), 1e-10, 1e4))
    if not np.isfinite(r).all():
        raise ValueError("Nonfinite residual")
    return (r + 3) / 4


MODES = ("continue", "local", "reset")
ALPHAS = (1.0, 0.75, 0.5, 0.25)
BASIS = np.column_stack([np.interp(np.arange(20), [0, 10, 19], y) for y in np.eye(3)])


def step(q, n, alpha):
    q.options_set("max_iter", int(n))
    q.options_set("globalization_fixed_step_length", float(alpha))
    st = int(q.solve())
    return st, int(q.get_stats("sqp_iter")), float(q.get_stats("time_tot")) * 1000


def start(q, obs, prev):
    initialize(q, np.r_[obs.position, obs.velocity], obs.parameters, shifted(prev))
    return step(q, 3, 1.0)


def state(q, obs, prev):
    u = q.get_flat("u").reshape(20, 2)
    res = residual_features(q)
    diff = u - shifted(prev)
    p = obs.parameters
    v = obs.velocity + 0.1 * u.cumsum(0)
    pos = obs.position + 0.1 * (v - 0.05 * u).cumsum(0)
    discs = p[1:, 4:-1].reshape(20, -1, 3)
    off = pos[:, None] - discs[:, :, :2]
    gap = np.linalg.norm(off, axis=2) - discs[:, :, 2] - p[1:, -1, None]
    i, j = np.unravel_index(gap.argmin(), gap.shape)
    return np.r_[
        features(obs, prev),
        res,
        u[[0, 10, 19]].ravel() / 2,
        abs(diff).mean(),
        abs(diff).max(),
        gap[:5].min(),
        gap[:15].min(),
        gap.min(),
        i / 20,
        off[i, j],
        np.max(abs(v)),
    ], u


def cold_reset(q):
    """Explicitly zero the complete iterate including all inequality multipliers."""
    zero = getattr(q, "_correction_zero", None)
    if zero is None:
        zero = q.store_iterate_to_flat_obj()
        for field in ("x", "u", "pi", "lam", "sl", "su", "z"):
            getattr(zero, field).fill(0.0)
        q._correction_zero = zero
    q.reset()
    q.load_iterate_from_flat_obj(zero)


def finish(q, obs, u, mode, a, z):
    # Local keeps duals and slack variables. Reset discards the entire solver iterate.
    if mode:
        if mode == 2:
            cold_reset(q)
        delta = BASIS @ (np.tanh(z.reshape(3, 2)) * (2.0 if mode == 2 else 0.65))
        guess = np.clip(delta + (u if mode == 1 else 0.0), -2.0, 2.0)
        initialize(q, np.r_[obs.position, obs.velocity], obs.parameters, guess)
    alpha = ALPHAS[a]
    if alpha == 1.0:
        st, it, ms = step(q, 37, 1.0)
    else:
        # Four initial full steps for a new trajectory; keep the original iterate for damping.
        st, it, ms = step(q, 4, 1.0) if mode else (2, 0, 0.0)
        if st == 2:
            st, k, t = step(q, 37 - it, alpha)
            it += k
            ms += t
    assert it <= 37
    return st, it, ms


def choose(w, x):
    v = np.clip((x - w["mean"]) / w["scale"], -5, 5)
    y = w["2.weight"] @ np.tanh(w["0.weight"] @ v + w["0.bias"]) + w["2.bias"]
    mode = int(y[:3].argmax())
    a = int(y[3:15].reshape(3, 4)[mode].argmax())
    z = y[15:27].reshape(2, 6)[max(0, mode - 1)]
    return mode, a, z


def solve(s, obs):
    q = s._acados_ocp_solver
    prev = s.control_plan()
    st, it, ms = start(q, obs, prev)
    label = ""
    if st == 2:
        assert it == 3
        if obs.obstacle_ids:
            x, u = state(q, obs, prev)
            mode, a, z = choose(ACTOR, x)
            label = MODES[mode] + "@" + str(ALPHAS[a])
            st, k, t = finish(q, obs, u, mode, a, z)
        else:
            # Empty reachability selections have no nearest-disc features.
            # Continue the current iterate within the same 40-iteration budget.
            st, k, t = step(q, 37, 1.0)
        it += k
        ms += t
    s.last_status = st
    s._mpc_feasible = st == 0
    if not st:
        s._mpc_u_plan = q.get_flat("u").reshape(20, 2).T.copy()
        s._mpc_x_plan = q.get_flat("x").reshape(21, 4)[:-1].T.copy()
    plan = s.control_plan()
    return (
        (None if st else plan[0].copy()),
        plan,
        dict(acados_status=st, sqp=it, solve_ms=ms, choice=label),
    )


prepare.acados_policy = solve
prepare.weights = WEIGHTS
