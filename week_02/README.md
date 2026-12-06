
cat > README.md <<'EOF'
# Week 2: Policy Improvement

## Warehouse Robot Policy Optimization

**Course:** INFO 7375 - Self-Improving AI

## 1. Overview

This project explores policy evaluation and policy
improvement in a simplified warehouse robot navigation
environment.

It extends the warehouse domain introduced in Week 1,
but simplifies the environment to focus on reinforcement
learning fundamentals and policy optimization.

The robot must navigate from a starting position to a
delivery location while avoiding obstacles and minimizing
movement costs.

The project implements:

- A minimal Markov Decision Process (MDP).
- A relational database schema using SQLite.
- SQLAlchemy models generated from the database schema.
- Iterative policy evaluation.
- Greedy policy improvement and policy iteration.
- Experiment persistence and visualization.
- Episode-based simulation and automated tests.

## 2. MDP Design

The environment is a deterministic 2 x 3 warehouse grid.

```text
+-------+-------+-------+
|  S0   | Wall  |   G   |
+-------+-------+-------+
|  S1   |  S2   |  S3   |
+-------+-------+-------+
```

| Component | Definition |
|-----------|------------|
| States | S0, S1, S2, S3, G |
| Actions | Up, Down, Left, Right |
| Start state | S0 |
| Terminal state | G |
| Reward | -1 per action, including entry into G |
| Discount factor | 0.9 |
| Transition model | Deterministic |
| Invalid movement | Remain in the current state |
| Initial policy | Uniform random, 0.25 per action |

There are five reachable states, four actions, and
sixteen state-action transitions.

The state representation satisfies the Markov property
because the next state and reward depend only on the
current state and selected action.

## 3. Database Design

SQLite is used to persist the environment, policies,
and experiment history.

The schema contains nine tables organized into three layers.

| Layer | Tables |
|-------|--------|
| Environment | state, action, transition |
| Policy | policy, policy_probability |
| Experiment | run, snapshot, state_value, action_value |

Each policy stores the probability of selecting an action
in a given nonterminal state.

Each snapshot records an evaluated policy, its state
and action values, and the improved policy when available.

The separation between environment data and policy-specific
values allows the system to track policy improvement
without modifying the underlying MDP.

The SQLAlchemy models are generated from schema.sql
using sqlacodegen.

## 4. Algorithms

### 4.1 Policy Evaluation

The initial policy selects each action with equal probability.

For the deterministic environment, action values are
calculated using:

$$
Q_\pi(s,a) = r + \gamma V_\pi(s')
$$

State values are calculated using:

$$
V_\pi(s) = \sum_a \pi(a|s)Q_\pi(s,a)
$$

All state values are initialized to zero. Synchronous
Bellman updates are applied until the maximum absolute
change is below 1e-9.

The terminal state always has a value of zero.

### 4.2 Policy Improvement

For each nonterminal state, the improved policy selects
the action with the highest action value.

$$
\pi'(s) = \arg\max_a Q_\pi(s,a)
$$

The selected action is assigned probability 1.0.

A consistent tie-breaking rule retains the previous
deterministic action when it remains optimal.

### 4.3 Policy Iteration

Policy iteration alternates between evaluation and
greedy improvement until the policy becomes stable.

The environment model remains unchanged throughout
the optimization process.

## 5. Experimental Results

### 5.1 Policy and State Value Comparison

![Policy comparison](results/run_2/policy_comparison.png)

The optimized policy improves the expected return of
every nonterminal state.

### 5.2 State Value Improvement

![State value comparison](results/run_2/value_comparison.png)

| State | Initial value | Optimal value |
|-------|--------------:|--------------:|
| S0 | -8.896365 | -3.439000 |
| S1 | -8.405860 | -2.710000 |
| S2 | -7.206850 | -1.900000 |
| S3 | -4.766438 | -1.000000 |
| G | 0.000000 | 0.000000 |

The expected discounted movement cost from the starting
state decreases by approximately 61.34%.

### 5.3 Policy Iteration History

| Iteration | Evaluation sweeps | Start value | Changed states |
|----------:|------------------:|------------:|---------------:|
| 0 | 155 | -8.896365 | 4 |
| 1 | 5 | -3.439000 | 0 |

The first iteration produces an improved policy.
The second iteration confirms that the policy is stable.

### 5.4 Episode Simulation

Both policies were evaluated using 2,000 simulated episodes,
a fixed random seed of 42, and a maximum of 1,000 actions
per episode.

| Metric | Random policy | Optimal policy |
|--------|--------------:|---------------:|
| Completion rate | 100% | 100% |
| Mean steps | 39.706 | 4.000 |
| Maximum observed steps | 230 | 4 |
| Theoretical return | -8.896365 | -3.439000 |
| Mean simulated return | -8.863828 | -3.439000 |
| Absolute return error | 0.032537 | 0.000000 |

The optimized policy reduces the sampled mean number
of steps by approximately 89.93%.

The small difference between the theoretical and simulated
returns of the random policy is due to finite-sample
variation.

The optimal policy is deterministic, producing the same
four-step trajectory in every simulated episode.

## 6. Optimal Policy

```text
S0 -> DOWN
S1 -> RIGHT
S2 -> RIGHT
S3 -> UP
```

The resulting trajectory is:

```text
S0 -> S1 -> S2 -> S3 -> G
```

The optimal discounted return from S0 is:

```text
-1 - 0.9 - 0.81 - 0.729 = -3.439
```

## 7. Project Structure

```text
week_02/
├── README.md
├── requirements.txt
├── schema.sql
├── models.py
├── mdp.py
├── database.py
├── policy_evaluation.py
├── policy_iteration.py
├── experiments.py
├── test_week02.py
├── run_all.py
├── week_02.ipynb
└── results/
    └── run_2/
        ├── iteration_history.csv
        ├── policy_comparison.png
        ├── simulation_summary.csv
        ├── state_values.csv
        └── value_comparison.png
```

## 8. Reproduce the Experiments

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the complete pipeline:

```bash
python run_all.py
```

Run automated tests separately:

```bash
python -m unittest -v
```

Regenerate SQLAlchemy models after creating the database:

```bash
sqlacodegen --generator declarative \
    sqlite:///warehouse.db --outfile models.py
```

The local SQLite database is generated automatically.
Each new experiment is stored under a new run ID.

The notebook provides an alternative interface for
executing the same experimental pipeline and displaying
its results.

## 9. Limitations and Future Work

The environment is deliberately small and deterministic.
The complete transition and reward model is known,
which makes dynamic programming applicable.

Real warehouse environments may involve uncertain
movement, moving obstacles, larger state spaces, and
incomplete knowledge of transition probabilities.

Future work could explore stochastic transitions,
Monte Carlo control, temporal-difference learning,
and larger warehouse layouts.

## 10. Reference

Sutton, R. S., and Barto, A. G. (2018).
Reinforcement Learning: An Introduction, 2nd Edition.

Chapter 3: Finite Markov Decision Processes.
Chapter 4: Dynamic Programming.
Chapter 5: Monte Carlo Methods.

https://incompleteideas.net/book/the-book-2nd.html
EOF
