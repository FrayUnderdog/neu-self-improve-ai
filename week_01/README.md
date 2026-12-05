# Week 01 — SPADE-Inspired Environment Designer

## 1. Project Overview

This project implements a simplified SPADE-inspired Environment Designer Agent for autonomous warehouse robot navigation using MiniGrid.

The objective is to progressively generate increasingly complex, executable, and solvable reinforcement learning environments through an LLM-driven generation and validation loop.

The project focuses on environment design rather than reinforcement learning policy training.

## 2. Environment Library Selection

**Library:** MiniGrid

**Domain:** Autonomous Warehouse Robot Navigation

- Repository: https://github.com/Farama-Foundation/Minigrid
- Documentation: https://minigrid.farama.org/
- Release Notes: https://minigrid.farama.org/release_notes/

MiniGrid was selected because it provides customizable grid-world environments, deterministic action execution, partial observations, object interactions, and built-in reward mechanisms.

Its official release notes report a release on October 15, 2026, demonstrating recent development activity.

The warehouse environment models navigation, obstacle avoidance, and mandatory key-door dependencies.

## 3. Environment Library Study

The initial experiments investigate MiniGrid's core APIs:

- `reset()`: Initializes an episode and returns the initial observation.
- `step(action)`: Executes an action and returns the next observation, reward, termination flags, and additional information.
- `_gen_grid()`: Constructs the initial environment layout.
- `render()`: Generates a visual representation of the environment.

The custom `WarehouseEnv` class inherits from `MiniGridEnv` and constructs environments dynamically from JSON specifications.

### Reinforcement Learning Formulation

| Component | Description |
|---|---|
| State | Agent position, direction, object locations, key possession, door states, and step count |
| Observation | Partial grid observation, agent direction, and mission |
| Action | Turning, moving forward, picking up objects, and interacting with doors |
| Transition | Deterministic environment dynamics implemented by MiniGrid |
| Reward | Positive terminal reward based on successful completion and action count |
| Episode | Environment initialization until termination or truncation |

## 4. Environment Designer Architecture

The system implements the following iterative workflow:

1. Construct a prompt using domain constraints, environment memory, and complexity targets.
2. Generate a structured environment specification using an LLM.
3. Validate the environment configuration.
4. Use BFS to verify solvability and measure the shortest solution length.
5. Replay the solution inside the actual MiniGrid environment.
6. Reject invalid or insufficiently complex candidates and provide feedback to the LLM.
7. Save accepted environments and evaluation metrics for subsequent iterations.

The implementation uses JSON-based environment generation to avoid executing arbitrary LLM-generated Python code.

### Complexity Metric

The primary complexity metric is the shortest valid solution length under the restricted action model.

Each accepted environment must require at least three additional actions compared with the previous accepted environment.

For environments containing a locked door, an additional search is performed with door unlocking disabled to ensure that the door cannot be bypassed.

## 5. Experimental Results

### 5.1 Progressive Environment Generation

The experiment successfully generated three environments from one manually designed baseline.

| Level | Shortest Solution Length | Improvement | Mandatory Locked Door |
|---|---:|---:|---|
| Baseline | 5 | — | No |
| Level 1 | 14 | +9 | No |
| Level 2 | 18 | +4 | Yes |
| Level 3 | 32 | +14 | Yes |

The shortest solution length increased from 5 to 32 actions, representing a 6.4x increase in the structural complexity metric.

All accepted environments were solvable and satisfied the progressive complexity requirement.

![Progressive Environment Complexity](results/20261205_125524_991008/complexity.png)

### 5.2 Environment Visualization

The following figure presents the initial and solved states of the baseline and three generated environments.

![Generated Environments](results/20261205_125524_991008/environments.png)

### 5.3 Generation Acceptance and Rejection

- Recorded generation attempts: 5
- Accepted environments: 3
- Rejected candidates: 2
- Acceptance rate: 60%

The rejected candidates included:

| Rejection Reason | Count |
|---|---:|
| Environment is unsolvable by BFS | 1 |
| The locked door can be bypassed | 1 |

These results demonstrate the operation of the validation and candidate rejection mechanisms during environment generation.

### 5.4 Automated Testing

All seven automated tests passed.

| Test Case | Result |
|---|---|
| Valid baseline | PASS |
| Valid locked-door environment | PASS |
| Overlapping objects | PASS |
| Out-of-bounds coordinates | PASS |
| Unreachable goal | PASS |
| Inaccessible key | PASS |
| Bypassable locked door | PASS |

Detailed experimental results are available in:

- [Generation Memory](results/20261205_125524_991008/memory.json)
- [Metrics](results/20261205_125524_991008/metrics.csv)
- [Experiment Summary](results/20261205_125524_991008/summary.json)

## 6. Installation and Usage

Create a Python virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure the LLM credentials in a local `.env` file using the fields in `.env.example`.

Run the baseline experiment:

```bash
python quick_start.py
```

Run the custom environment demonstration:

```bash
python demo_warehouse.py
```

Run automated tests:

```bash
python -m unittest discover -s tests -v
```

Generate three progressively complex environments:

```bash
python main.py --rounds 3
```

Reproduce the recorded experimental results without additional LLM calls:

```bash
python experiments.py results/20261205_125524_991008
```

## 7. Differences from Original SPADE and Limitations

This implementation adapts the Environment Designer component of SPADE rather than reproducing the complete reinforcement learning framework.

- The LLM parameters remain fixed throughout the generation process.
- Environment improvement is driven by contextual feedback and memory.
- BFS-based structural complexity is used instead of hint-based regret.
- The generated environment space is restricted to navigation, obstacles, and a maximum of one key-door pair.
- BFS uses full environment information and a restricted action model.
- Structural complexity does not necessarily represent the difficulty experienced by a partially observable reasoning agent.
- The experiment demonstrates feasibility in one three-round run but does not establish general statistical reliability.

## 8. Conclusion

The experimental results demonstrate that the proposed Environment Designer can automatically generate progressively more complex warehouse navigation environments while enforcing validity, solvability, and task dependency constraints.

The generation, validation, feedback, and memory loop achieves the assignment's environment generation objective without reinforcement learning policy training.

## References

1. SPADE: Self-Play in Adaptive Synthetic Executable Environments (2026).
2. MiniGrid: https://github.com/Farama-Foundation/Minigrid
3. Gymnasium: https://gymnasium.farama.org/
