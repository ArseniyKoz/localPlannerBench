# Imitation learning для отбора препятствий в MPC

Селектор `inputs/imitation_learning.py:prepare` выбирает переменное число дисков перед существующим acados MPC. Гипотеза состоит в том, что уменьшение входа снижает полную задержку планирования при сохранении безопасных завершений. Точку подключения можно передать стандартному `input_bench.py run --candidate`. Веса загружаются один раз при импорте. Для применения нужны NumPy и уже включённый в ветку `weights.npz`.

## Метод

Для каждого replay-наблюдения Full MPC решает исходную задачу после сброса решателя. Публичный интерфейс возвращает статус acados и план ускорений. Из этого плана восстанавливается траектория двойного интегратора на всех 21 узлах, включая терминальный. Для диска $j$ берётся минимальный поверхностный зазор

$$
d_j = \min_k\big(\lVert p_k^* - o_{jk}\rVert_2 - r_{\mathrm{robot},k} - r_{jk}\big),\qquad
y_j = \mathbf{1}[d_j < 0.6\,\mathrm{m}].
$$

Этот порог близости задан до обучения. Отказы Full MPC и невалидные планы учитываются по сценам в `dataset.json`. Разметка производится на узлах. В оценке безопасности штатный benchmark проверяет зазоры между узлами с учётом всех исходных препятствий.

В каждой строке признаков 20 чисел. Вход включает относительную геометрию в системе направления на цель, скорости, сближение, прогнозные зазоры и время минимума для инерционного и номинального движения к цели, а также число и локальную плотность дисков. Номинальный путь строится из текущего положения, цели и скорости. Экспертная траектория участвует только в вычислении меток.

MLP `20 → 32 → 16 → 1` использует два слоя ReLU и sigmoid. Нормализация обучается на train-сценах. Adam минимизирует weighted binary cross-entropy, вес положительного класса равен отношению числа отрицательных примеров к числу положительных, с минимумом 1. Порог классификации выбирается на других dev-сценах как максимальный порог с recall не ниже 99%. Селектор передаёт `score >= threshold` в порядке исходных ID. При смене набора стенд сбрасывает warm start, поэтому отчёт учитывает смену набора между соседними вызовами.

## Воспроизведение

Из корня репозитория запустите штатную настройку Python 3.9 и acados v0.4.5. Команды ниже рассчитаны на Linux. Требования к системе приведены в [документации стенда](../../examples/point_robot/moving_obstacles/README.md).

```sh
python3 tools/input_bench.py setup
python3 tools/input_bench.py test tests/test_imitation_learning.py
```

С включёнными весами benchmark можно запускать сразу. Укажите новые каталоги для каждого эксперимента. Для сопоставимых задержек закрепите все прогоны за одним доступным логическим CPU, например добавив `taskset -c CPU` перед командами benchmark.

```sh
PY=.input-ab/venv/bin/python
"$PY" -m methods.imitation_learning.benchmark --smoke --out results/il-smoke
"$PY" -m methods.imitation_learning.benchmark --out results/il-dev
```

`benchmark` вызывает стандартные `run` и `verify`. Полный dev-прогон сравнивает MLP и два встроенных селектора с тремя парными запусками Full MPC на всех 32 dev-сценах в обоих режимах. Каждая пара использует одни сцены и одни настройки решателя.

Для воспроизведения обучения из тех же сцен выполните:

```sh
export ACADOS_SOURCE_DIR="$PWD/.input-ab/acados"
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
"$PY" -m methods.imitation_learning.collect_dataset --out results/il-data
"$PY" -m methods.imitation_learning.train --dataset results/il-data \
  --weights results/il-data/weights.npz --report results/il-data/training.json
"$PY" -m methods.imitation_learning.evaluate --run results/il-dev \
  --training results/il-data/training.json --dataset results/il-data/dataset.npz \
  --weights methods/imitation_learning/weights.npz --out results/il-report
```

Collector берёт 16 сценариев с seed 0 для обучения и 16 с seed 1 для валидации. Идентификаторы сцен, число решений с каждым статусом, seed обучения, настройки и контрольные суммы записываются вместе с результатами. `train` пишет новые веса в указанный каталог, а `prepare` читает веса из `methods/imitation_learning/weights.npz`. Чтобы измерить заново обученную модель, положите её по этому пути перед запуском. 128 test-сцен зарезервированы для общей оценки.

Скрипт отчёта выделяет валидационные сцены из полного dev-прогона. Для отдельного сравнения MLP с Full MPC на этих сценах можно запустить `benchmark --validation results/il-data/training.json --out results/il-validation`. [Результаты MVP](results.md) · [Материал для презентации на английском](presentation.md)
