"""Share native solver builds across cases while isolating optimizer state between arms."""

from copy import copy
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

from plannerbenchmark.planner.acadosMpcPlanner import AcadosMpcConfig, AcadosMpcPlanner


class SolverBuildError(RuntimeError):
    """Infrastructure failure; abort before recording any more decisions."""


class AcadosBuilds:
    def __init__(self, directory, settings):
        self.directory = Path(directory)
        self.settings = settings
        self.collision_weight = AcadosMpcConfig(**settings).w_coll
        self.solvers = {}
        self.builds = []

    def for_size(self, exp, count):
        world_count = len(exp.obstacles())
        # Upstream averages the potentials over all world objects. A retained
        # object must carry the same coefficient in the full and reduced models.
        weight = self.collision_weight * (count / world_count)
        limits = tuple(float(x) for bound in exp.limits() for x in bound)
        key = (exp.dt(), limits, count, weight)
        if key in self.solvers:
            return self.solvers[key], 0.0
        start = perf_counter_ns()
        reduced = copy(exp)
        # Native model construction reads only the length here. The numerical
        # centres and radii at every stage come from the participant's matrix.
        reduced._obstacles = exp.obstacles()[:count]
        build = self.directory / f"model_{len(self.solvers)}"
        build.mkdir()
        try:
            solver = AcadosMpcPlanner(
                reduced,
                build_directory=str(build),
                **dict(self.settings, w_coll=weight),
            )
        except Exception as exc:
            raise SolverBuildError(
                f"could not build native acados MPC for {count} obstacles: {exc}"
            ) from exc
        elapsed = (perf_counter_ns() - start) / 1e6
        self.solvers[key] = solver
        self.builds.append(
            dict(
                dt=exp.dt(),
                world_obstacles=world_count,
                mpc_obstacles=count,
                collision_weight=weight,
                ms=elapsed,
            )
        )
        return solver, elapsed


class AcadosInputs:
    baseline = "acados"

    def __init__(self, exp, builds, policy=None):
        self.policy = policy
        self.exp, self.builds = exp, builds
        self.config = AcadosMpcConfig(**builds.settings)
        self.reset_for_comparison()

    def reset_for_comparison(self):
        self.previous_ids = None

    def solve_prepared(self, obs, inputs):
        solver, build_ms = self.builds.for_size(self.exp, len(obs.obstacle_ids))
        if self.previous_ids != obs.obstacle_ids:
            solver.reset_for_comparison()
        self.previous_ids = obs.obstacle_ids
        if self.policy is not None:
            # The IDs already refer to the selected slots. Use the matching
            # forecast columns for both the policy features and the solver.
            action, plan, diagnostics = self.policy(solver, replace(obs, parameters=inputs))
            diagnostics["solver_setup_ms"] = build_ms
            return action, plan, diagnostics
        action = solver.computeAction(
            obs.position, obs.velocity, stage_parameters=inputs
        )
        return (
            action,
            solver.control_plan(),
            dict(
                acados_status=solver.last_status,
                solver_setup_ms=build_ms,
                sqp=int(solver._acados_ocp_solver.get_stats("sqp_iter")),
                solve_ms=1000 * float(solver._acados_ocp_solver.get_stats("time_tot")),
            ),
        )
