"""Reproduce the two README examples from the team's verified dev run."""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = ("oncoming-n10-s00", "crossing-n10-s00")


def capture(directory, tmp):
    import yaml
    from unittest.mock import patch
    from inputs import adaptive_ppo as policy
    from plannerbenchmark.exec.acados_inputs import AcadosBuilds, AcadosInputs
    from plannerbenchmark.generic.experiment import Experiment
    from plannerbenchmark.input_ab import Scene
    from plannerbenchmark.input_study import expand_suite

    suite = expand_suite(ROOT / "examples/point_robot/moving_obstacles/study.yaml", tmp)
    settings = yaml.safe_load(suite["planner"].read_text(encoding="utf-8"))
    builds = AcadosBuilds(tmp, dict(settings, adaptive_ppo=True))
    with (directory / "calls.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["mode"] == "closed_loop"
            and r["repeat"] == "1"
            and r["candidate"].endswith("adaptive_ppo.py:prepare")
        ]
    for case in CASES:
        config = suite["cases"][case]
        exp = Experiment(config["experiment"])
        planner = AcadosInputs(exp, builds, policy.solve)
        scene = Scene(
            exp, planner.config, config["obstacle_acceleration_bounds_mps2"], exp.T()
        )
        a, b = [
            [r for r in rows if r["case"] == case and r["arm"] == arm] for arm in "AB"
        ]
        assert a[-1]["outcome"] == "solver_failed" and len(b) == 100
        solver, _ = builds.for_size(exp, len(scene.ids))
        q = solver._acados_ocp_solver
        step = policy.step

        def snapshot():
            return q.get_flat("x").reshape(21, 4)[:, :2].copy()

        def trace(*args):
            before = snapshot()
            result = step(*args)
            history.append((before, snapshot()))
            return result

        plans = []
        with patch.object(policy, "step", trace):
            for k, row in enumerate(b):
                history = []
                state = np.array([row[key] for key in ("x", "y", "vx", "vy")], float)
                obs = scene.observation(k, state[:2], state[2:])
                action, _, diag = planner.solve_prepared(obs, policy.prepare(obs))
                assert diag["choice"] == row["choice"] and diag["sqp"] == int(
                    row["sqp"]
                )
                np.testing.assert_allclose(
                    action, np.array([row["ax"], row["ay"]], float), atol=1e-7
                )
                plans.append(
                    [
                        history[0][0],
                        history[0][1],
                        history[min(1, len(history) - 1)][0],
                        snapshot(),
                    ]
                )

        def path(rows):
            return np.array([[r["x"], r["y"]] for r in rows], float)

        np.savez(
            tmp / (case + ".npz"),
            a=path(a),
            b=np.vstack((path(b), [float(b[-1][f"next_{v}"]) for v in "xy"])),
            plans=plans,
            discs=scene.params[:101, 4:-1].reshape(101, -1, 3),
            radius=scene.params[0, -1],
            goal=scene.params[0, 2:4],
            choice=[r["choice"] for r in b],
            sqp=[int(r["sqp"]) for r in b],
        )


def draw(case, d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from PIL import Image

    folder = ROOT / "docs" / "ppo"
    folder.mkdir(exist_ok=True, parents=True)
    dark, teal, red, blue, gold = "#132D46", "#00796B", "#C13C43", "#3964B7", "#AC5800"
    fig = plt.figure(figsize=(9.6, 6), dpi=100, facecolor="#F5F8FB")
    title = "Встречное движение" if case == CASES[0] else "Пересечение траекторий"

    def axes(box, x, y):
        ax = fig.add_axes(box, xlim=x, ylim=y, aspect="equal")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#64768B", labelsize=9, pad=5)
        ax.set_axisbelow(True)
        ax.grid(color="#E5EDF3")
        return ax

    def label(x, y, s, c=dark, size=12, bold=False):
        return fig.text(
            x, y, s, color=c, fontsize=size, weight="bold" if bold else "normal"
        )

    label(0.055, 0.923, title, size=19, bold=True)
    label(0.71, 0.925, case, size=12)
    label(0.055, 0.86, "●   PPO + acados", teal, 12, True)
    label(0.303, 0.86, "– –   План на 2 с", blue)
    label(0.553, 0.86, "×   Штатный MPC", red)
    label(0.799, 0.86, "◎   Цель", gold)
    ax = axes(
        [0.06, 0.185, 0.9, 0.625],
        (-4.3, 4.3),
        (-1.32, 2.4) if case == CASES[1] else (-1.6, 2.12),
    )
    ax.add_patch(Circle(d["goal"], 0.3, facecolor="#FFE7B0", edgecolor=gold, lw=2))
    discs = [
        ax.add_patch(Circle((0, 0), r, facecolor="#94A4B7", edgecolor="#54697D"))
        for x, y, r in d["discs"][0]
    ]
    (a,) = ax.plot([], [], color=red, lw=2, ls="--")
    (b,) = ax.plot([], [], color=teal, lw=3)
    (future,) = ax.plot([], [], color=blue, lw=2, ls=(0, (3, 3)))
    (marker,) = ax.plot([], [], color=red, marker="x", ms=11, mew=3, zorder=6)
    robot = ax.add_patch(
        Circle(
            (0, 0),
            float(d["radius"]),
            facecolor=teal,
            edgecolor="white",
            lw=2,
            zorder=5,
        )
    )
    timer = label(0.055, 0.085, "", size=14, bold=True)
    status = label(0.25, 0.085, "", teal, 13, True)
    baseline = label(0.64, 0.085, "", red, 12)
    label(
        0.055,
        0.03,
        "Координаты в метрах  ·  Серые диски движутся по заданным траекториям  ·  Шаг 0,1 с",
        size=10,
    )
    frames = []
    failure = len(d["a"]) - 1
    for k in range(101) if case == CASES[0] else [50]:
        for disc, (x, y, _) in zip(discs, d["discs"][k]):
            disc.center = (x, y)
        a.set_data(*d["a"][: k + 1].T)
        marker.set_data(*d["a"][[min(k, failure)]].T)
        robot.center = d["b"][k]
        b.set_data(*d["b"][: k + 1].T)
        future.set_data(*(d["plans"][k, 3].T if k < 100 else ([], [])))
        timer.set_text(f"t = {k / 10:.1f} с")
        if k < 100:
            mode = d["choice"][k].split("@")[0]
            status.set_text(f"{mode.title() or 'Без PPO'}  ·  SQP {d['sqp'][k]}")
        else:
            status.set_text("Цель достигнута")
        baseline.set_text(
            f"Отказ MPC на {failure / 10:.1f} с"
            if k >= failure
            else "Штатный MPC движется"
        )
        fig.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).quantize(
                128
            )
        )
    frames[len(frames) // 2].save(folder / (case + ".png"))
    if case == CASES[0]:
        frames[0].save(
            folder / "oncoming.gif",
            save_all=True,
            append_images=frames[1:],
            loop=0,
            duration=[100] * 100 + [1800],
            disposal=2,
        )
    plt.close(fig)

    fig = plt.figure(figsize=(11, 4.4), dpi=140, facecolor="#F5F8FB")
    label(0.04, 0.89, "Как PPO меняет начальное приближение", size=19, bold=True)
    for i, (text, c) in enumerate(
        zip(("После 3 итераций", "Поправка PPO", "Решение acados"), (red, gold, teal))
    ):
        label(0.04 + 0.28 * i, 0.79, "●  " + text, c, 12, True)
    k, yrange = (2, (-0.8, 1.58)) if case == CASES[0] else (0, (0.12, 2.5))
    ax = axes([0.055, 0.16, 0.422, 0.53], (-3.45, 0.75), yrange)
    for path, c, ls in zip(d["plans"][k, 1:], (red, gold, teal), ("--", ":", "-")):
        ax.plot(*path.T, color=c, lw=2.3, ls=ls)
        ax.plot(*path[-1], "o", color=c, ms=6)
    ax.plot(*d["b"][k], "o", color=dark)
    label(0.065, 0.05, "Траектории на горизонте 2 с, м", size=10)
    label(0.535, 0.61, title, size=15, bold=True)
    label(
        0.535,
        0.50,
        f"t = {k / 10:.1f} с   ·   {d['choice'][k]}   ·   {d['sqp'][k]} итераций SQP",
        size=12,
    )
    label(0.535, 0.365, "Конечная точка прогноза (x, y), м", size=11, bold=True)
    for idx, (path, c, desc) in enumerate(
        zip(
            d["plans"][k, 1:],
            (red, gold, teal),
            ("После 3 итераций", "После PPO", "После acados"),
        )
    ):
        label(0.535, 0.28 - 0.08 * idx, desc, c, 11)
        label(
            0.787,
            0.28 - 0.08 * idx,
            f"({path[-1, 0]:.2f}, {path[-1, 1]:.2f})",
            c,
            11,
            True,
        )
    fig.savefig(folder / (case + "-plan.png"))
    plt.close(fig)


def main():
    if sys.argv[1] == "--capture":
        capture(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    from tools.input_bench import PYTHON, runtime_env

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [PYTHON, "-B", __file__, "--capture", Path(sys.argv[1]).resolve(), tmp],
            cwd=ROOT,
            env=runtime_env(),
            check=True,
        )
        for case in CASES:
            with np.load(Path(tmp) / (case + ".npz")) as data:
                draw(case, dict(data))


if __name__ == "__main__":
    main()
