import csv
import random
from pathlib import Path
from statistics import mean

import matplotlib

# Save figures without requiring a desktop GUI.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sqlalchemy import select

from database import engine, tables
from mdp import START_STATE
from policy_evaluation import load_model, load_policy


RESULTS_DIR = Path(__file__).resolve().parent / "results"

EPISODES = 2000
MAX_STEPS = 1000
SEED = 42

ARROWS = {
    "up": "↑",
    "down": "↓",
    "left": "←",
    "right": "→",
}


def load_experiment():
    """Load the latest converged policy iteration run."""

    with engine.connect() as conn:

        run_table = tables["run"]

        run = conn.execute(
            select(run_table)
            .where(
                run_table.c.algorithm == "policy_iteration",
                run_table.c.status == "converged",
            )
            .order_by(run_table.c.id.desc())
            .limit(1)
        ).mappings().first()

        if run is None:
            raise RuntimeError(
                "Run policy_iteration.py first."
            )

        snapshot_table = tables["snapshot"]

        snapshots = conn.execute(
            select(snapshot_table)
            .where(snapshot_table.c.run_id == run["id"])
            .order_by(snapshot_table.c.iteration)
        ).mappings().all()

        state_rows = conn.execute(
            select(tables["state"])
        ).mappings().all()

        states, terminals, transitions = load_model(conn)

        history = []

        for snapshot in snapshots:

            value_table = tables["state_value"]

            rows = conn.execute(
                select(value_table).where(
                    value_table.c.snapshot_id == snapshot["id"]
                )
            ).mappings()

            V = {
                row["state_id"]: row["value"]
                for row in rows
            }

            policy = load_policy(
                conn,
                snapshot["target_policy_id"],
            )

            history.append({
                "iteration": snapshot["iteration"],
                "policy_id": snapshot["target_policy_id"],
                "sweeps": snapshot["evaluation_sweeps"],
                "delta": snapshot["max_delta"],
                "V": V,
                "policy": policy,
            })

    return run, state_rows, terminals, transitions, history


def plot_policy_grid(state_rows, history, output_dir):
    """Compare the initial and final policies."""

    rows = max(s["row_index"] for s in state_rows) + 1
    cols = max(s["column_index"] for s in state_rows) + 1

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.5),
        constrained_layout=True,
    )

    # Use the same color scale for both policies.
    min_value = min(
        value
        for snapshot in [history[0], history[-1]]
        for value in snapshot["V"].values()
    )

    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#555555")

    for ax, snapshot, title in zip(
        axes,
        [history[0], history[-1]],
        ["Initial Random Policy", "Optimal Policy"],
    ):

        V = snapshot["V"]
        policy = snapshot["policy"]

        grid = np.full((rows, cols), np.nan)

        for s in state_rows:
            r = s["row_index"]
            c = s["column_index"]

            grid[r, c] = V[s["id"]]

        image = ax.imshow(
            grid,
            cmap=cmap,
            vmin=min_value,
            vmax=0,
        )

        for s in state_rows:

            state = s["id"]
            r = s["row_index"]
            c = s["column_index"]

            if s["is_terminal"]:
                action_text = "GOAL"
            else:
                probabilities = policy[state]

                best = max(
                    probabilities,
                    key=probabilities.get,
                )

                if probabilities[best] == 1.0:
                    action_text = ARROWS[best]
                else:
                    action_text = "Random"

            text_color = (
                "white"
                if V[state] < min_value * 0.75
                else "black"
            )

            ax.text(
                c,
                r,
                f"{state}\n{action_text}\nV={V[state]:.3f}",
                ha="center",
                va="center",
                fontsize=12,
                color=text_color,
            )

        # Mark blocked cells.
        for r in range(rows):
            for c in range(cols):
                if np.isnan(grid[r, c]):
                    ax.text(
                        c, r, "Wall",
                        ha="center",
                        va="center",
                        color="white",
                    )

        ax.set_title(title)
        ax.set_xticks(range(cols))
        ax.set_yticks(range(rows))

        ax.set_xticks(
            np.arange(-0.5, cols, 1),
            minor=True,
        )

        ax.set_yticks(
            np.arange(-0.5, rows, 1),
            minor=True,
        )

        ax.grid(
            which="minor",
            color="black",
            linewidth=1,
        )

        ax.tick_params(
            which="minor",
            bottom=False,
            left=False,
        )

    fig.colorbar(
        image,
        ax=axes,
        label="Expected Discounted Return",
        shrink=0.8,
    )

    fig.savefig(
        output_dir / "policy_comparison.png",
        dpi=180,
    )

    plt.close(fig)


def plot_value_comparison(history, output_dir):
    """Plot state values before and after improvement."""

    initial_V = history[0]["V"]
    final_V = history[-1]["V"]

    states = sorted(initial_V)

    x = np.arange(len(states))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        x - width / 2,
        [initial_V[s] for s in states],
        width,
        label="Initial Policy",
    )

    ax.bar(
        x + width / 2,
        [final_V[s] for s in states],
        width,
        label="Optimal Policy",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(states)

    ax.set_ylabel("Expected Discounted Return")
    ax.set_title("State Value Improvement")

    ax.axhline(0, color="black", linewidth=0.8)

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_dir / "value_comparison.png",
        dpi=180,
    )

    plt.close(fig)


def simulate_policy(policy, terminals, transitions, gamma):
    """Estimate policy performance using sampled episodes."""

    rng = random.Random(SEED)

    step_counts = []
    returns = []
    completed = 0

    for _ in range(EPISODES):

        state = START_STATE
        total_return = 0.0
        discount = 1.0

        for step_count in range(1, MAX_STEPS + 1):

            # Sample an action according to the policy.
            actions = sorted(policy[state])

            action = rng.choices(
                actions,
                weights=[
                    policy[state][a]
                    for a in actions
                ],
                k=1,
            )[0]

            # Execute the action in the deterministic MDP.
            next_state, reward = transitions[state][action]

            total_return += discount * reward
            discount *= gamma

            state = next_state

            if state in terminals:
                completed += 1
                break

        step_counts.append(step_count)
        returns.append(total_return)

    return {
        "episodes": EPISODES,
        "completed": completed,
        "completion_rate": completed / EPISODES,
        "mean_steps": mean(step_counts),
        "mean_return": mean(returns),
        "max_steps_observed": max(step_counts),
    }


def export_csv(rows, path):
    """Export experiment records to a CSV file."""

    with path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    run, states, terminals, transitions, history = (
        load_experiment()
    )

    output_dir = RESULTS_DIR / f"run_{run['id']}"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    gamma = run["gamma"]

    # Experiment 1: Policy and value heatmaps.
    plot_policy_grid(states, history, output_dir)

    # Experiment 2: State value comparison.
    plot_value_comparison(history, output_dir)

    value_rows = [
        {
            "state": state,
            "initial_value": history[0]["V"][state],
            "optimal_value": history[-1]["V"][state],
            "improvement": (
                history[-1]["V"][state]
                - history[0]["V"][state]
            ),
        }
        for state in sorted(history[0]["V"])
    ]

    export_csv(
        value_rows,
        output_dir / "state_values.csv",
    )

    iteration_rows = [
        {
            "iteration": item["iteration"],
            "policy_id": item["policy_id"],
            "evaluation_sweeps": item["sweeps"],
            "max_delta": item["delta"],
            "start_value": item["V"][START_STATE],
        }
        for item in history
    ]

    export_csv(
        iteration_rows,
        output_dir / "iteration_history.csv",
    )

    # Experiment 3: Simulate both policies.
    simulation_rows = []

    for name, snapshot in [
        ("initial", history[0]),
        ("optimal", history[-1]),
    ]:

        metrics = simulate_policy(
            snapshot["policy"],
            terminals,
            transitions,
            gamma,
        )

        theoretical_value = snapshot["V"][START_STATE]

        simulation_rows.append({
            "policy": name,
            "theoretical_value": theoretical_value,
            **metrics,
            "absolute_value_error": abs(
                metrics["mean_return"] - theoretical_value
            ),
        })

    export_csv(
        simulation_rows,
        output_dir / "simulation_summary.csv",
    )

    print("Experiment Run ID:", run["id"])
    print("Episodes per policy:", EPISODES)
    print("Max steps per episode:", MAX_STEPS)
    print("Random seed:", SEED)

    for result in simulation_rows:

        print(f"\n=== {result['policy'].title()} Policy ===")

        print(
            "Completion rate:",
            f"{result['completion_rate']:.2%}",
        )

        print(
            "Mean steps:",
            f"{result['mean_steps']:.3f}",
        )

        print(
            "Theoretical value:",
            f"{result['theoretical_value']:.6f}",
        )

        print(
            "Mean simulated return:",
            f"{result['mean_return']:.6f}",
        )

        print(
            "Absolute value error:",
            f"{result['absolute_value_error']:.6f}",
        )

        print(
            "Max steps observed:",
            result["max_steps_observed"],
        )

    initial = simulation_rows[0]
    optimal = simulation_rows[1]

    # Validate the deterministic optimal policy.
    assert optimal["completion_rate"] == 1.0
    assert optimal["mean_steps"] == 4
    assert optimal["max_steps_observed"] == 4
    assert optimal["absolute_value_error"] < 1e-7

    step_reduction = (
        1 - optimal["mean_steps"] / initial["mean_steps"]
    ) * 100

    print(
        f"\nSampled step reduction: {step_reduction:.2f}%"
    )

    print("\nGenerated files:")

    for path in sorted(output_dir.iterdir()):
        print("-", path.relative_to(RESULTS_DIR.parent))

    print("\nAll experiment checks passed.")


if __name__ == "__main__":
    main()
