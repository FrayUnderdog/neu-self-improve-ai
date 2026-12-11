import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path("../results/search_r1")


def load(filename):
    return json.loads(
        (ROOT / filename).read_text()
    )


def save_csv(filename, rows):
    with (ROOT / filename).open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", ROOT / filename)


# Experiment 1: official checkpoints.
baseline_rows = []

for method, filename, paper_em in [
    ("Direct Inference", "direct-summary.json", 2.4),
    ("Official GRPO", "grpo-summary.json", 23.2),
    ("Official PPO", "ppo-summary.json", 26.4),
]:
    data = load(filename)

    assert data["total"] == 125

    em = data["correct"] / data["total"] * 100

    baseline_rows.append({
        "method": method,
        "paper_em_percent": paper_em,
        "our_em_percent": round(em, 2),
        "difference_pp": round(em - paper_em, 2),
        "correct": data["correct"],
        "total": data["total"],
    })

save_csv("baseline_comparison.csv", baseline_rows)


# Experiment 2: self-trained models.
evaluation_rows = []

for method in ["base", "grpo", "ppo"]:
    data = load(f"final-{method}-summary.json")

    assert data["total"] == 125

    evaluation_rows.append({
        "method": method,
        "correct": data["correct"],
        "total": data["total"],
        "em_percent": data["exact_match"] * 100,
        "answer_rate_percent": data["answer_rate"] * 100,
        "average_searches": round(
            data["average_searches"], 3
        ),
        "average_model_tokens": round(
            data["average_model_tokens"], 2
        ),
        "runtime_seconds": round(
            data["elapsed_seconds"], 2
        ),
    })

save_csv("final_evaluation.csv", evaluation_rows)


# Experiment 3: training metrics.
training_rows = []

for method in ["grpo", "ppo"]:
    data = load(f"{method}-train-100-summary.json")

    logs = [
        row for row in data["log_history"]
        if "reward" in row
    ]

    assert data["steps"] == 100
    assert len(logs) == 100

    training_rows.append({
        "algorithm": method,
        "rollout_rounds": data["steps"],
        "total_rollouts": data["steps"] * data["batch_size"],
        "optimizer_updates": data.get(
            "optimizer_updates", data["steps"]
        ),
        "mean_reward": round(
            mean(r["reward"] for r in logs), 4
        ),
        "runtime_seconds": round(
            data["elapsed_seconds"], 2
        ),
        "peak_gpu_memory_gib": round(
            data["peak_gpu_memory_gib"], 2
        ),
    })

save_csv("training_comparison.csv", training_rows)

print("\n=== Training Comparison ===")

for row in training_rows:
    print(json.dumps(row, indent=2))

print("\nAll result summaries generated.")
