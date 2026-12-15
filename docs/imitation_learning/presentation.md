# Adaptive obstacle selection for MPC

## Motivation and problem statement

- MPC solves a larger optimization problem when it receives every predicted obstacle. Preselecting obstacle forecasts can reduce solve time in dense scenes.
- Learn a relevance score for each moving disc. A threshold determines the number of retained inputs at each planning step. The existing MPC uses its original dynamics, horizon and constraints.

## Expert data generation

- Run Full MPC on the standard replay observations. Recover its 21-knot trajectory from the optimized accelerations.
- Label a disc as relevant if its minimum surface-to-surface clearance along the expert plan is below 0.60 m. Track failed expert solves separately.
- Use 16 development scenes for training and 16 distinct development scenes for threshold calibration. Each split covers four motion families and four obstacle counts.

## Feature extraction and model

- Twenty inputs per disc describe goal-relative geometry, closing speed, inertial and goal-directed forecast clearance, and local obstacle context.
- The network has two ReLU layers of width 32 and 16 and one sigmoid output. Weighted binary cross-entropy upweights relevant obstacles. At inference, NumPy produces scores using the current observation and its forecast.

## Experimental setup

- Paired replay and closed-loop trials on 32 development scenes, with 1 to 20 moving discs and a 2 s prediction horizon. Compare against Full MPC, nearest-three and closest-approach-three.
- Replay measures the same states across methods. Closed-loop scoring checks the executed trajectory against every disc, with continuous-time clearance bounds. Planning latency includes input preparation and the MPC call. Solver generation and compilation are measured separately.

## Results and trade-offs

- Full MPC produced 3,162 usable plans from 3,200 replay observations. The MLP reached **99.05% recall**, **47.33% precision** and **0.914 average precision** on the held-out development scenes.
- The MLP removed **85.5%** of replay obstacle inputs. Replay p95 fell from **12.61 to 6.72 ms**, while closed-loop p95 rose from **11.22 to 19.60 ms**. Values are averages of per-scene percentiles on one pinned AMD Ryzen 5 5500U logical CPU.
- Safe closed-loop completions were **28/32** for Full MPC, **25/32** for nearest-three, **27/32** for closest-approach-three and **19/32** for the MLP. On the 16 held-out development scenes, Full MPC completed **15/16** safely and MLP completed **9/16**.
- The MLP recorded six episodes with confirmed contact, compared with zero for Full MPC. The experiment found a lower replay tail latency alongside worse closed-loop latency and safety.

[Latency and safe goal completion figure](latency_safety.pdf) · [Obstacle count figure](selected_obstacles.pdf)

## Limitations and future work

- Proximity labels describe the optimized expert path. Removing an obstacle can make the reduced MPC choose a different path, which helps explain why high label recall is an incomplete safety proxy.
- The study uses development scenes and cold replay training states. The 128 test scenes remain reserved for the team comparison.
- A follow-up can evaluate conservative overrides and labels that capture the consequences of obstacle removal using the closed-loop validation scenes.
