import argparse
import csv
import json

from pathlib import Path
from collections import Counter

import matplotlib

# Use a non-interactive backend for WSL.
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from main import MIN_IMPROVEMENT
from warehouse_env import WarehouseEnv
from validator import evaluate


def render_environment(config, actions):

    env = WarehouseEnv(config)

    try:
        env.reset(seed=42)

        # Capture the initial environment.
        initial_image = env.render().copy()

        # Replay the validated solution.
        for action in actions:
            _, _, terminated, truncated, _ = env.step(action)

            if terminated or truncated:
                break

        # Capture the final environment.
        final_image = env.render().copy()

        return initial_image, final_image

    finally:
        env.close()


def run_experiments(run_dir):

    run_dir = Path(run_dir)

    with (run_dir / "memory.json").open() as f:
        memory = json.load(f)

    if not memory:
        raise ValueError("Experiment memory is empty.")

    rows = []
    images = []

    previous_steps = None

    for index, record in enumerate(memory):

        level = record["level"]
        config = record["config"]

        if level != index:
            raise ValueError("Unexpected level sequence.")

        # Re-run validation instead of trusting saved metrics.
        metrics = evaluate(config)

        if metrics != record["metrics"]:
            raise ValueError(
                f"Level {level}: metrics cannot be reproduced."
            )

        steps = metrics["solution_steps"]

        # Check progressive complexity.
        if previous_steps is not None:
            if steps < previous_steps + MIN_IMPROVEMENT:
                raise ValueError(
                    f"Level {level}: complexity check failed."
                )

        # Check mandatory task dependencies.
        expected_doors = 1 if level >= 2 else 0

        if metrics["locked_door_count"] != expected_doors:
            raise ValueError(
                f"Level {level}: door requirement failed."
            )

        improvement = (
            steps - previous_steps
            if previous_steps is not None
            else 0
        )

        rows.append({
            "level": level,
            "grid_size": metrics["grid_size"],
            "obstacle_count": metrics["obstacle_count"],
            "locked_doors": metrics["locked_door_count"],
            "solution_steps": steps,
            "improvement": improvement,
            "reward": metrics["reward"],
            "solvable": metrics["solvable"]
        })

        images.append(
            render_environment(config, metrics["solution"])
        )

        previous_steps = steps

        print(f"Level {level}: VERIFIED, {steps} actions")

    # Export metrics as CSV.
    with (run_dir / "metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    # Plot progressive complexity.
    levels = [row["level"] for row in rows]
    steps = [row["solution_steps"] for row in rows]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(levels, steps, marker="o", linewidth=2)

    for level, count in zip(levels, steps):
        ax.annotate(
            str(count),
            (level, count),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center"
        )

    ax.set_title("Progressive Environment Complexity")
    ax.set_xlabel("Generation Level")
    ax.set_ylabel("Shortest Solution Length")
    ax.set_xticks(levels)
    ax.margins(y=0.2)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(run_dir / "complexity.png", dpi=200)
    plt.close(fig)

    # Visualize initial and final environment states.
    fig, axes = plt.subplots(
        2,
        len(images),
        figsize=(4 * len(images), 8),
        squeeze=False
    )

    for i, (initial, final) in enumerate(images):

        axes[0][i].imshow(initial)
        axes[0][i].set_title(f"Level {i} - Initial")

        axes[1][i].imshow(final)
        axes[1][i].set_title(
            f"Level {i} - Solved ({steps[i]} actions)"
        )

        axes[0][i].axis("off")
        axes[1][i].axis("off")

    fig.tight_layout()
    fig.savefig(run_dir / "environments.png", dpi=200)
    plt.close(fig)

    # Analyze rejected generation attempts.
    rejected_files = list(run_dir.glob("rejected_*.json"))
    rejection_reasons = Counter()

    for path in rejected_files:
        with path.open() as f:
            record = json.load(f)

        rejection_reasons[record["error"]] += 1

    generated_count = len(rows) - 1
    rejected_count = len(rejected_files)
    total_attempts = generated_count + rejected_count

    summary = {
        "baseline_steps": steps[0],
        "final_steps": steps[-1],
        "complexity_growth": round(
            steps[-1] / steps[0], 2
        ),
        "generated_environments": generated_count,
        "rejected_candidates": rejected_count,
        "recorded_attempts": total_attempts,
        "acceptance_rate": (
            round(generated_count / total_attempts, 4)
            if total_attempts else None
        ),
        "rejection_reasons": dict(rejection_reasons),
        "all_environments_solvable": all(
            row["solvable"] for row in rows
        ),
        "progressive_complexity_verified": len(rows) > 1,
        "three_rounds_completed": generated_count == 3
    }

    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\n=== Experiment Summary ===")
    print(json.dumps(summary, indent=4))

    if generated_count != 3:
        print("WARNING: Three-round experiment is incomplete.")

    print("\nReport saved to:", run_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "run_dir",
        help="Directory containing memory.json"
    )

    args = parser.parse_args()

    run_experiments(args.run_dir)