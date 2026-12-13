"""Install and run the point-robot input benchmark without changing the system Python."""

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.environ.get("LOCALPLANNER_AB_RUNTIME", ROOT / ".input-ab")).resolve()
ACADOS = RUNTIME / "acados"
REVISION = "0285deb9dc6918680c53fb7f18c8fa64591dcb18"
WINDOWS = os.name == "nt"
PYTHON = RUNTIME / "venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")


def command(*args, env=None):
    subprocess.run([str(a) for a in args], cwd=ROOT, env=env, check=True)


def setup():
    if sys.platform not in ("win32", "linux") or platform.machine().lower() not in (
        "amd64",
        "x86_64",
    ):
        raise ValueError("the supplied native build targets x86-64 Windows and Linux")
    RUNTIME.mkdir(parents=True, exist_ok=True)
    if not ACADOS.exists():
        command(
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            "v0.4.5",
            "https://github.com/acados/acados.git",
            ACADOS,
        )
    revision = subprocess.check_output(
        ["git", "-C", str(ACADOS), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise ValueError(f"expected acados {REVISION} in {ACADOS}, found {revision}")
    command(
        "git",
        "-C",
        ACADOS,
        "submodule",
        "update",
        "--init",
        "--depth",
        "1",
        "--",
        "external/blasfeo",
        "external/hpipm",
    )
    build = RUNTIME / "build"
    configure = [
        "cmake",
        "-S",
        ACADOS,
        "-B",
        build,
        "-DBUILD_SHARED_LIBS=ON",
        "-DBLASFEO_TARGET=GENERIC",
        "-DHPIPM_TARGET=GENERIC",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
        "-DACADOS_INSTALL_DIR=" + ACADOS.as_posix(),
    ]
    if WINDOWS:
        configure.extend(
            [
                "-G",
                "Visual Studio 17 2022",
                "-A",
                "x64",
                "-DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON",
            ]
        )
    command(*configure)
    command("cmake", "--build", build, "--config", "Release", "--parallel", "4")
    command("cmake", "--install", build, "--config", "Release")

    binary = ACADOS / "bin" / ("t_renderer.exe" if WINDOWS else "t_renderer")
    binary.parent.mkdir(exist_ok=True)
    sha = (
        "a65342025dcd475a75fa7370028ab9e6dfba3d675cdd56c165f54324d4f846aa"
        if WINDOWS
        else "390063f34a8e13620564b4a136012270168e1421dd7920a747048749e1d99718"
    )
    if not binary.is_file() or hashlib.sha256(binary.read_bytes()).hexdigest() != sha:
        asset = "t_renderer-v0.0.34-" + ("windows" if WINDOWS else "linux")
        with urlopen(
            "https://github.com/acados/tera_renderer/releases/download/v0.0.34/"
            + asset,
            timeout=90,
        ) as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("tera renderer checksum mismatch")
        binary.write_bytes(data)
    binary.chmod(0o755)
    if not PYTHON.is_file():
        command("uv", "venv", "--python", "3.9", RUNTIME / "venv")
    # gym 0.21 predates the newer wheel metadata validator.
    command(
        "uv",
        "pip",
        "install",
        "--link-mode",
        "copy",
        "--python",
        PYTHON,
        "pip==23.3.2",
        "setuptools==65.5.0",
        "wheel==0.38.4",
    )
    command(
        PYTHON,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-build-isolation",
        "gym==0.21.0",
        "numpy==1.23.5",
        "scipy==1.10.1",
        "clarabel==0.11.1",
        "casadi==3.6.7",
        "matplotlib==3.7.5",
        "planarenvs==1.0.4",
        "motion-planning-scenes==0.1.22",
        "forwardkinematics==1.0.6",
        "pyyaml==6.0.2",
        "pytest==6.2.5",
        ACADOS / "interfaces/acados_template",
    )


def runtime_env():
    env = dict(
        os.environ,
        ACADOS_SOURCE_DIR=str(ACADOS),
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(RUNTIME / "mpl"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONUTF8="1",
        CMAKE_POLICY_VERSION_MINIMUM="3.5",
    )
    if WINDOWS:
        env["PATH"] = str(ACADOS / "bin") + os.pathsep + env["PATH"]
        env["CMAKE_GENERATOR"] = "Visual Studio 17 2022"
    else:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, (str(ACADOS / "lib"), env.get("LD_LIBRARY_PATH")))
        )
    return env


def main(args):
    if args == ["setup"]:
        setup()
    elif args and args[0] in ("run", "baselines", "test", "freeze", "verify"):
        if not PYTHON.is_file():
            raise ValueError("run 'python tools/input_bench.py setup' first")
        if args[0] == "verify":
            command(
                PYTHON,
                "-B",
                "-m",
                "plannerbenchmark.exec.verify_inputs",
                *args[1:],
                env=runtime_env(),
            )
        elif args[0] in ("run", "baselines", "freeze"):
            command(
                PYTHON,
                "-B",
                "-m",
                "plannerbenchmark.exec.input_ab"
                if args[0] in ("run", "baselines")
                else "plannerbenchmark.exec.freeze_inputs",
                *(["--raw-only"] if args[0] == "baselines" else []),
                *args[1:],
                env=runtime_env(),
            )
        else:
            command(
                PYTHON,
                "-B",
                "-m",
                "pytest",
                "-q",
                "tests/test_input_ab.py",
                "tests/test_fixed_normal.py",
                "tests/test_input_study.py",
                *args[1:],
                env=runtime_env(),
            )
    else:
        raise ValueError(
            "usage: python tools/input_bench.py setup | test | run [options] | baselines [options] | verify RESULTS | freeze --out NEW_DIR"
        )


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
