# AI Treasure Hunter

AI Treasure Hunter is an interactive reinforcement learning demonstration developed for the **Advances in Intelligent Systems** module at **Hochschule Düsseldorf**. An agent navigates four 8×8 worlds, learning when a longer route to a larger treasure is worth the extra steps and risk.

> **Research question**
>
> How does an agent balance immediate rewards, exploration, risk and long-term rewards across different environments?

[Screenshots](#screenshots) · [Installation](#installation) · [Usage](#usage) · [Graphical interface](#graphical-interface) · [Learning approach](#learning-approach) · [Experiments](#experiments-and-evaluation) · [Project structure](#project-structure)

## Screenshots

![Dashboard showing the evaluated route to the small treasure on Map 03, the reward curve and evaluation totals](docs/screenshots/dashboard.png)

On Map 03, the trained agent reaches the small treasure in seven steps for a total reward of +4. The right panel separates the 500 training episodes from this single evaluation.

| Training paths | Exploration heatmap | Learned policy |
| --- | --- | --- |
| [![Recent paths and reward curve](docs/screenshots/paths.png)](docs/screenshots/paths.png) | [![Visit counts and treasure discovery rates](docs/screenshots/heatmap.png)](docs/screenshots/heatmap.png) | [![Policy arrows and Q-values for the starting cell](docs/screenshots/policy.png)](docs/screenshots/policy.png) |
| Compare recent routes and the reward curve. | See where the agent explored and how discovery rates changed. | Inspect the Q-values behind a move. |

## Features

- Train a tabular Q-learning agent in four predefined 8×8 environments.
- Adjust learning rate, discount factor, exploration rate, episode count and trap penalty.
- Watch training paths, explore the heatmap and inspect the learned policy and Q-values.
- Compare reward and treasure discovery charts, then replay an evaluation at adjustable speed.
- Run reproducible experiments with configurable seeds, export CSV files and analyse saved results.

## Installation

Use Python 3.10 or 3.11 on Windows. The commands below run in PowerShell from the repository root. Python 3.10 was used for verification.

Create a virtual environment and activate it if PowerShell permits scripts.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install NumPy, Matplotlib and Pygame from [requirements.txt](requirements.txt).

```powershell
python -m pip install -r requirements.txt
```

**Without activation**, skip the activation line and use the environment’s interpreter directly. No execution policy change is required.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m gui
```

## Usage

Use the following commands with the selected Python environment. Without activation, replace `python` with `.\.venv\Scripts\python.exe` throughout.

| Task | PowerShell command |
| --- | --- |
| Launch the graphical simulator | `python -m gui` |
| Open the console menu | `python main.py` |
| Run integration checks | `python -m tests.check_gui` |

The console menu supports training, evaluation, seeded experiments, CSV analysis and map inspection. **Running experiments can overwrite existing map result CSVs** in the working directory.

The checks compare GUI and core results on all four maps using SDL’s dummy display. They also regenerate the four images in [docs/screenshots](docs/screenshots/).

## Graphical interface

1. **Choose a map.** Hover over the settings for explanations.
2. **Train Agent** starts a fresh Q-table. The agent explores and updates its estimates after each action. Switch views or charts while the background worker trains.
3. **Evaluate Agent** runs one episode with the trained table. The cyan route replays the result. Speed controls playback only.
4. **Reset** clears results while keeping settings. Changing maps or training parameters also clears the previous run.

**Evaluation** temporarily sets epsilon to zero and leaves the Q-table unchanged. When several actions share the highest Q-value, the agent randomly selects among them. Repeated evaluations can therefore follow different routes.

| View | What it shows |
| --- | --- |
| Paths | Up to four recent training routes, refreshed every 50 episodes. Green and gold indicate small and large treasures. Red indicates a timeout. The newest route is brightest. |
| Heatmap | Visits including the start and repeated positions. Square-root scaling keeps less frequently visited cells visible. |
| Policy | Arrows for every highest-valued action in trained states. Hollow dots indicate untrained states. |
| Q-value Inspector | Hover over a non-wall cell to see coordinates, visit count, all four Q-values and preferred actions. |
| Reward Curve | Total reward per training episode and a 50-episode moving average. |
| Treasure Discovery Rate | Percentages of episodes ending at each treasure or timing out over the latest 100 episodes at each point. |

**F11** toggles fullscreen. **Escape** leaves fullscreen or closes the window when windowed. See the [GUI guide](gui/README.md) for more detail.

## Learning approach

Tabular Q-learning stores an estimate of the long-term reward for each possible move from each cell. The agent updates one entry after taking an action.

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]
$$

| Term | Meaning in AI Treasure Hunter |
| --- | --- |
| State $s$ | The agent’s current row and column. The next position is $s'$. |
| Action $a$ | Move up, right, down or left. |
| Reward $r$ | By default, an ordinary step earns −1, a blocked move −2, a trap −10, the small treasure +10 and the large treasure +30. |
| Q-table | An 8×8×4 array of state–action estimates, initially zero. |
| Learning rate $\alpha$ | How far the estimate moves towards the new target after one step. |
| Discount factor $\gamma$ | How much the best estimated future reward contributes to the target. |
| Exploration rate $\epsilon$ | The probability of choosing a random action during training. |

With **epsilon-greedy selection**, the agent explores with probability $\epsilon$. Otherwise it selects a highest-valued action, breaking ties randomly. Epsilon affects which experiences the agent collects. Alpha and gamma determine how those experiences change the table.

The update combines the immediate reward with the best discounted estimate at the next cell. Reaching either treasure ends the episode, so the future contribution is zero. A larger gamma gives a distant treasure more influence, but extra steps and traps still cost points. In the dashboard example, six ordinary steps followed by the small treasure yield $6(-1)+10=4$.

## Experiments and evaluation

The [experiment runner](experiments.py) creates a fresh agent for each run and seeds both Python’s random generator and NumPy. Repeating a configuration with different seeds helps reveal how exploration and random tie-breaking affect results. The same seed range is reused across configurations for comparison. Individual runs accept an explicit seed.

### Completed comparison

The four map files cover **600 runs and 1,200,000 training episodes**. Each map used five configurations, 30 runs per configuration (seeds 0–29) and 2,000 episodes per run. The learning rate was 0.1 and the trap penalty was −10 throughout.

| Parameter | A | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exploration rate (epsilon) | 0.1 | 0.3 | 0.5 | 0.3 | 0.5 |
| Discount factor (gamma) | 0.90 | 0.90 | 0.90 | 0.99 | 0.99 |

**Training** records counts for each outcome across the full run and separately for the final 100 episodes. **Evaluation** records one path, total reward, step count and treasure outcome per trained agent.

| Phase | Small treasure | Large treasure | No treasure |
| --- | ---: | ---: | ---: |
| All training episodes | 1,187,920 | 8,676 | 3,404 |
| Post-training evaluations | 600 | 0 | 0 |

The agent discovered the large treasure during exploration, yet every recorded evaluation ended at the small treasure. Finding a destination during training does not establish that the learned policy will choose it. These results do not establish optimality.

The totals use only [Map 0](map_0_results.csv), [Map 1](map_1_results.csv), [Map 2](map_2_results.csv) and [Map 3](map_3_results.csv). The separate comparison and experiment exports are excluded.

## Project structure

| Location | Responsibility |
| --- | --- |
| [enviroment.py](enviroment.py) | Movement, rewards, terminal states and step limits |
| [maps.py](maps.py) | Four grid definitions |
| [qlearningagent.py](qlearningagent.py) | Q-table, action selection and learning updates |
| [training.py](training.py) | Shared training and evaluation, episode history and console plots |
| [main.py](main.py) | Console menu |
| [experiments.py](experiments.py) | Seeded runs, default configurations, statistics and CSV export |
| [gui/](gui/) | Pygame entry point, background worker, board and dashboard |
| [run-gui.ps1](run-gui.ps1) | Optional launcher using Python on PATH where PowerShell scripts are enabled |
| [tests/check_gui.py](tests/check_gui.py) | Seeded integration checks and screenshot capture |
| [docs/screenshots/](docs/screenshots/) | GUI images used in this guide |
| Root CSV files | Per-map results, [configuration comparison](configuration_comparison.csv) and [experiment results](experiment_results.csv) |

## Limitations and future work

The current agent learns a separate table for each discrete 8×8 environment. Training and evaluation start at (0, 0), with a default limit of 100 steps. A constant exploration rate does not guarantee that the agent samples every useful route. The project has yet to compare the learned policy against an optimal benchmark.

### Future work

- Build a custom map editor.
- Implement Value Iteration as an optimal-policy benchmark.
- Compare epsilon decay with constant exploration rates.
- Extend experiments across additional environments and parameter settings.

## License

This repository does not currently include a license file.
