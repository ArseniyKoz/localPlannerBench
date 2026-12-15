Local Motion Planning Benchmark Suite
=====================================

[Инструкция участнику команды — как добавить метод и отправить его на сравнение](guide.md)

[Сравнение восьми методов на 128 сценах](docs/team_benchmark/README.md) · [Презентация PDF](presentation/main.pdf)

[Multi-Step PPO для acados — алгоритм, результаты и запуск](docs/ppo/README.md)

This repository is meant to allow quick comparison between different
local motion planning algorithms. Running and postprocessing is
available and we aim to offer a nice interface to implement a wrapper to
your own motion planner.

## Проверка входных данных MPC

Робот движется в двумерной среде `localPlannerBench`. Ветка A передаёт acados прогнозы всех препятствий. Ветка B вызывает функцию участника перед тем же MPC. Качество обоих планов оценивается по всему миру.

```sh
python tools/input_bench.py setup
python tools/input_bench.py run --out results/full
```

Это полный запуск двух способов выбора объектов. Первый выбирает до трёх ближайших сейчас, второй — до трёх с наименьшим прогнозным зазором. Каждый сравнивается с полным входом на 21 000 одинаковых состояниях. В сумме это 84 000 вызовов replay и 648 эпизодов с исполнением действий на 162 сценах. Два авторских эксперимента сохранены целиком. Ещё 160 сцен построены в этом форке средствами `localPlannerBench`, из них 32 предназначены для разработки и 128 для итоговой проверки.

Участник добавляет `inputs/my_method.py` с функцией `prepare(obs)`. Можно изменить прогноз или вернуть `obs.select_obstacles(ids)` с выбранными объектами. Несколько методов можно указать в одном запуске.

```sh
python tools/input_bench.py run --candidate inputs/my_method.py:prepare --candidate inputs/closest_approach_three.py:prepare --out results/team
```

В `comparison.csv` смотрите строки `split=test`, `family=all`. В них приведены парное изменение задержки, достижение цели без столкновения и интервалы по сценам. `summary.csv` описывает каждый эпизод, `calls.csv` — каждое решение, `manifest.json` — конфигурацию и сборки. [Сцены, требования, интерфейс и метрики](examples/point_robot/moving_obstacles/README.md)

Восемь ранее перенесённых стратегий Clarabel можно выбрать через `run --baseline ИМЯ`. Команда `baselines --out results/references` запускает все восемь на полном входе в replay. [Каталог стратегий](plannerbenchmark/fixed_normal/README.md)

### Контрольный прогон acados

13 декабря 2026 года полный запуск на Intel Core i5-12500H занял 13 мин 35 с. Обе ветви каждой пары работали на одном логическом CPU. Таблица показывает среднее по 128 отложенным сценам от p95 полной задержки в каждой сцене и число поездок, завершённых у цели без столкновения.

| Подготовка входа | p95 с полным входом | p95 с выбором | Безопасно у цели с полным входом | Безопасно у цели с выбором |
|---|---:|---:|---:|---:|
| Три ближайших сейчас | 8,14 мс | 5,81 мс | 120/128 | 109/128 |
| Три по прогнозному сближению | 8,61 мс | 5,99 мс | 120/128 | 112/128 |

Полный журнал, таблицы и манифест доступны в выпуске. [Результаты и контрольные суммы](https://github.com/ArseniyKoz/localPlannerBench/releases/tag/point-robot-inputs-v1)

Screenshots
-----------

<table>
 <tr>
  <td> Trajectory planar arm</td>
  <td> Trajectory point robot</td>
  <td> Simulation panda arm</td>
 </tr>
 <tr>
  <td> <img src="docs/source/img/trajectory_planar_arm.png" width="250"/> </td>
  <td> <img src="docs/source/img/trajectory_point_robot.png" width="250"/> </td>  
  <td> <img src="docs/source/img/trajectory_panda.gif" width="250"/> </td>  
 </tr>
</table>
<table>
 <tr>
  <td> Evaluation of series</td>
 </tr>
 <tr>
  <td> <img src="docs/source/img/results_comparison.png" width="500"/> </td>
 </tr>
</table>

Getting started
===============

This is the guide to quickly get going with the local motion planning
benchmark suite.

Pre-requisites
--------------

-   Linux Ubuntu LTS &gt;= 18.04
-   Python &gt;3.6, &lt; 3.10
-   pip3
-   gnuplot (`sudo apt install gnuplot`)
-   \[Optional\] [poetry](https://python-poetry.org/docs/)
-   \[Optional\] [embotech forces
    pro](https://www.embotech.com/products/forcespro/overview/) for mpc
-   \[Optional\] [acados_template](https://github.com/acados/acados/tree/master/interfaces/acados_template) for mpc

Installation
------------

You first have to download the repository

``` {.sourceCode .bash}
git clone https://github.com/ArseniyKoz/localPlannerBench.git
```

Then, you can install the package using pip as:

``` {.sourceCode .bash}
pip3 install .
```

Optional: Installation with poetry
----------------------------------

If you want to use [poetry](https://python-poetry.org/docs/), you have
to install it first. See their webpage for instructions
[docs](https://python-poetry.org/docs/). Once poetry is installed, you
can install the virtual environment with the following commands. Note
that during the first installation `poetry update` takes up to 300 secs.

``` {.sourceCode .bash}
poetry update
poetry install
```

The virtual environment is entered by

``` {.sourceCode .bash}
poetry shell
```

Tutorial
--------

### Simple

The following is a very simple example case containing a point mass robot and a PD planner.

Run an experiments:

Experiments should be added in separate folder in `examples`. One
very simple example can be found in this folder. Note that you need to
active your poetry shell if you have installed the package using poetry
by

``` {.sourceCode .bash}
poetry shell
```

> Or alternatively active your virtual python environment

Then you navigate there by

``` {.sourceCode .bash}
cd examples/point_robot
```

Then the experiment is run with the command line interface

``` {.sourceCode .bash}
runner -c setup/exp.yaml -p setup/pdplanner.yaml --render
```

Postprocessing:

The experiments can be postprocessed using the provide executable. Again make sure you are in the virtual environment, when
using poetry run: 
(`poetry shell`)

``` {.sourceCode .bash}
cd examples/point_robot
```

The you can run the post processor with arguments as

``` {.sourceCode .bash}
post_process --exp path/to/experiment -k time2Goal pathLength --plot
```

![Example trajectory](docs/source/img/trajectory_point_robot.png)

### Advanced

To showcase the power of localPlannerBench we would also like to show you a more complex example, containing the 7-DoF frankaemika panda robot arm and a custom opensource [acados](https://github.com/acados/acados) based MPC planner.

Again make sure you are in your virtual python environment.
``` {.sourceCode .bash}
poetry shell
```

Install [acados_template](https://github.com/acados/acados/tree/master/interfaces/acados_template) inside of the virtual environment if you haven't already.

Then you navigate to 

``` {.sourceCode .bash}
cd examples/panda_arm
```

Then the experiment is run with the command line interface

``` {.sourceCode .bash}
runner -c setup/exp.yaml -p setup/acados_mpc.yaml --render
```

<img src="docs/source/img/panda_arm_acados_mpc.gif" width="70%"/>

The you can run the post processor with arguments as

``` {.sourceCode .bash}
post_process --exp results --latest -k time2Goal pathLength --plot
```

![Example trajectory](docs/source/img/trajectory_panda_acados_mpc.png)


