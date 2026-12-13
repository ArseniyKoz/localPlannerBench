# Как добавить свой метод подготовки входа MPC

Ваша задача — выбрать, какие данные о препятствиях передать MPC. Стенд сравнит ваш метод (B) с полным прогнозом (A) при одном и том же MPC. Время подготовки входит в задержку, а безопасность обеих траекторий проверяется по всем препятствиям.

## 1. Подготовьте свою ветку

Сделайте [форк репозитория команды](https://github.com/ArseniyKoz/localPlannerBench/fork). В командах ниже замените `YOUR_LOGIN` на свой GitHub-логин, а `my_selector` — на уникальное имя метода.

Для установки нужны Python, Git, CMake, uv и компилятор C/C++. [Требования для Windows и Linux](examples/point_robot/moving_obstacles/README.md#полный-запуск)

```sh
git clone https://github.com/YOUR_LOGIN/localPlannerBench.git
cd localPlannerBench
git switch -c methods/my_selector
python tools/input_bench.py setup
```

## 2. Реализуйте `prepare(obs)`

Скопируйте `inputs/nearest_three.py` в `inputs/my_selector.py` и замените алгоритм внутри `prepare(obs)`. Функция получает положение и скорость робота, ID препятствий и их прогнозы. Для отбора объектов верните `obs.select_obstacles(ids)`. Для изменения прогноза можно вернуть изменённую копию `obs.parameters`. [Пример отбора](inputs/nearest_three.py) · [Пример изменения прогноза](inputs/hold_positions.py)

## 3. Проверьте метод на 32 сценах разработки

Запустите метод и проверьте его результаты из корня репозитория.

```sh
python tools/input_bench.py run --split dev --candidate inputs/my_selector.py:prepare --out results/dev-my_selector
python tools/input_bench.py verify results/dev-my_selector
```

При повторном запуске укажите новый каталог результатов в обеих командах. В `results/dev-my_selector/comparison.csv` выберите строки `split=dev`, `family=all` и смотрите столбец `mean_across_scenarios`.

| Метрика | Как читать |
|---|---|
| `p95_delta_B_minus_A_ms` | Значение −2 означает, что 95-й процентиль времени подготовки и решения снизился в среднем по сценам на 2 мс. |
| `safe_goal_delta_B_minus_A` | При значении −0,0625 метод дал на две безопасные поездки до цели меньше за 32 сцены (−6,25 процентного пункта). |

## 4. Отправьте метод на общее сравнение

```sh
git add inputs/my_selector.py
git commit -m "Add my_selector input method"
git push -u origin methods/my_selector
```

Откройте pull request на GitHub. В поле **base repository** выберите **`ArseniyKoz/localPlannerBench`**, в поле **base** — **`main`**. Источник — ветка `methods/my_selector` вашего форка.

Для сдачи достаточно кода метода и строки подключения `inputs/my_selector.py:prepare` в описании pull request. Организатор прогонит присланные методы на одном компьютере с одинаковыми настройками.
