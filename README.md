# Genetic Programming for Cellular Automata-Based Building Evacuation

![Evacuation simulation](docs/evacuation.gif)

<sub>[View the original map](docs/h3_source.png)</sub>

This project is inspired by the work of *Silva et al. — Simulation of Collective Pedestrian Dynamics in Indoor Environments with Surmountable Obstacles*, in which they propose the Choice-Without-Waiting (CWW) evacuation rule.
Under CWW, if a pedestrian's preferred cell is occupied, they immediately move to the next-best vacant cell in their 8-neighbor neighborhood rather than staying stationary.

I implemented this cellular automata framework and integrated a Genetic Programming (GP) system with the goal of discovering new movement rules that can outperform standard heuristics and improve the pedestrian evacuation metrics.

## Cellular Automata (CA) Rules
- The floor plan is modeled as 2D spatial mtrix where each grid cell represents 0.4 m * 0.4 m, corresponding to the standard area occupied by an adult in high-density crowds
- Each discrete time step corresponds to $\Delta t = 0.4 \text{s}$ , based on a normal adult walking speed of $1.0\text{ m/s}$ 
- Movement is governed by a Moore neighborhood of radius 1, allowing each agent to evaluate up to 8 adjacent neighboring cells plus the option to remain stationary.
- Distance propagation and movement across diagonal vertices connecting two structural wall cells are explicitly blocked to prevent wavefronts and agents from "clipping" through wall corners
- To model human reaction delay and non-determinism, any pedestrian that chooses to move undergoes a 5% ($p=0.05$) probability slowdown check, remaining stationary for that step if triggered.
- When two or more agents select the exact same free target cell during time step $t$, a uniform random lottery selects exactly 1 winner to occupy the cell.

Each cell on the grid is assigned one of four state codes:
- `0 (FREE)`: Open, walkable space (corridors, rooms)
- `1 (WALL)`: Impassable structural walls and columns
- `2 (OBSTACLE)`: Surmountable classroom desks/benches with an overtaking probability z=0.70
- `3 (EXIT)`: Cells where pedestrians exit the simulation

## GP Explaination

The GP is used here to evolve the pedestrian movement rules. The GP implementation uses [DEAP](https://deap.readthedocs.io/), a Python framework for evolutionary algorithms.

### Representation

Each individual is represented by a GP expression tree that defines a pedestrian movement scoring function.

The function receives four input features:

- `delta_s`: difference in weighted shortest-path distance to the nearest exit between the current cell and a candidate cell. Positive values indicate progress towards an exit.
- `density_local`: fraction of occupied neighboring cells around the candidate cell.
- `density_exit`: fraction of occupied neighboring cells around the nearest exit.
- `t_wait`: pedestrian's cumulative waiting time.

The scoring function returns a numerical value for each candidate cell. The CA selects the candidate with the highest score.

### Primitive set

GP trees are constructed using the following primitives:

| Type | Functions |
|---|---|
| Arithmetic | Addition, subtraction, multiplication, protected divison |
| Terminals | `delta_s`, `density_local`, `density_exit`, `t_wait` |


The GP evolution uses the following parameters:

| Parameter | Value |
|---|---:|
| Population size | 100 |
| Number of generations | 50 |
| Initial population | Half-and-half |
| Initial tree depth | 1–2 |
| Selection | Tournament selection |
| Tournament size | 3 |
| Crossover | One-point crossover |
| Crossover probability | 0.8 |
| Mutation | Uniform mutation |
| Mutation probability | 0.15 |
| Mutation expression depth | 0–2 |
| Elitism | 2 individuals |
| Maximum tree height | 6 |

### Fitness evaluation

The objective is to minimize a fitness function combining evacuation time, the number of stranded pedestrians, and pedestrian blockage:

$$
F = T_{\text{evac}} + \lambda_s N_{\text{stranded}} + w_b \sum_t B(t)
$$

where:

- $T_{\text{evac}}$ is the evacuation completion time. If evacuation is not completed within the simulation limit, the maximum number of simulation steps is used.
- $N_{\text{stranded}}$ is the number of pedestrians still inside the building when the simulation ends.
- $B(t)$ is the ratio of blocked pedestrians at timestep \(t\).
- $\lambda_s$ and $w_b$ are weighting coefficients.

Each individual is evaluated using five fixed training seeds. Its fitness is the mean cost across the five simulations.

### Implementation

The GP components are organized in the `gp/` package:

- `primitives.py`: defines the GP primitive set.
- `baseline_trees.py`: defines and compiles manually designed baseline trees, and handles GP tree serialization.
- `evaluation.py`: evaluates individuals by running CA simulations and calculating fitness.
- `evolution.py`: configures DEAP and executes the evolutionary process.

## Preliminary Results

This experiments represents an initial evaluation of the GP-evolved movement rule compared with the two manually defined baselines (Mininimum distance and CWW).

The GP tree was evolved using the `classroom` scenario and the features described in the GP section. The resulting tree was then evaluated in three scenarios: `classroom`, `emptyroom`, and `h3`.

Each configuration was evaluated over 20 simulation runs.

| Scenario | Scoring rule | Completed runs | Evacuation time (mean ± std) | Total waiting time (mean ± std) |
|---|---|---:|---:|---:|
| Emptyroom | Minimum-distance | 20/20 | 29.65 ± 2.13 | 126.95 ± 27.37 |
| Emptyroom | Crowd-aware | 20/20 | 28.60 ± 2.62 | 107.35 ± 32.00 |
| Emptyroom | GP-evolved | 12/20 | 22.50 ± 2.20* | 175.25 ± 397.95 |
| Classroom | Minimum-distance | 20/20 | 21.40 ± 1.67 | 23.55 ± 6.53 |
| Classroom | Crowd-aware | 20/20 | 21.40 ± 1.67 | 23.55 ± 6.53 |
| Classroom | GP-evolved | 20/20 | 21.70 ± 2.20 | 20.95 ± 7.32 |
| H3 | Minimum-distance | 20/20 | 129.00 ± 16.94 | 3123.40 ± 464.98 |
| H3 | Crowd-aware | 20/20 | 97.30 ± 9.19 | 2221.45 ± 263.47 |
| H3 | GP-evolved | 14/20 | 67.79 ± 4.41* | 1207.15 ± 139.78 |

*Evacuation-time statistics for the GP-evolved rule are calculated only from completed runs. Waiting-time statistics include all runs.*

These experiments suggest that the GP approach can find better movement rules. However, considering the simulations that did not reach completion, some tuning of the evolutionary parameters and simulation configuration is still needed.

## Setup

This project uses the [uv](https://docs.astral.sh/uv/) tool. Install it, then set up the project environment and install its dependencies by running inside the project folder:

```bash
uv sync
```

Python 3.13 or newer required.

## Usage

Run the two baseline simulations (or run with no arguments):

```bash
uv run gp-ca-evacuation --baselines
```

Run GP evolution to find and save a tree, then run a simulation with it:

```bash
uv run gp-ca-evacuation --evolve
uv run gp-ca-evacuation --tree results/best_tree.txt
```

Choose a geometry with `--scenario classroom`, `--scenario emptyroom`, or
`--scenario h3` (the default is classroom). Add `--visualize` to replay
simulations or `--debug` to log simulation details. Use `--runs` to evaluate a
strategy over multiple seeds; the CLI reports the mean and sample standard
deviation for evacuation time, stranded pedestrians, and total waiting time.
Strategies use the same seed range, allowing paired comparisons. `--seed-start`
sets the first seed (default: `0`):

```bash
uv run gp-ca-evacuation --baselines --scenario emptyroom --visualize
uv run gp-ca-evacuation --scenario emptyroom --baselines --runs 20 --seed-start 1
uv run gp-ca-evacuation --scenario emptyroom --tree results/best_tree.txt --runs 20 --seed-start 1
```

The last two commands compare the baselines and GP tree on seeds 1–20. Using a
new seed range for evaluation helps avoid relying only on seeds used while
selecting a tree. Evacuation-time statistics include completed runs only; the
completion count is shown in the output.

## References

- **Silva, E. C., Damazo, G. S., Oliveira, G. M. B., and Martins, L. G. A.** "Cellular Automata-Based Model for Simulation of Collective Pedestrian Dynamics in Indoor Environments with Surmountable Obstacles." *Proceedings of the 17th International Conference on Agents and Artificial Intelligence (ICAART 2025)*, Vol. 2, pp. 463–471. DOI: [`10.5220/0013186300003890`](https://doi.org/10.5220/0013186300003890)


## AI Disclosure

Large Language Models (LLMs) were used during the development of this project. In particular, the PyGame visualization was entirely designed and implemented by GitHub Copilot. LLMs were also used to assist with writing and modifying code, as well as troubleshooting and refining parts of the implementation.

The project ideas, simulation design, software architecture, and organization of the codebase were developed by me. I also made the technical and design decisions throughout the project and take full responsibility for the final implementation, including its limitations, errors, and bugs.