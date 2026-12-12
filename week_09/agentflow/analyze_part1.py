import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "part1"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def read_json(name):
    return json.loads(
        (RESULTS / name).read_text(encoding="utf-8")
    )


def read_predictions(name):
    rows = [
        json.loads(line)
        for line in (RESULTS / name).read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert len(rows) == 125
    assert len({r["id"] for r in rows}) == 125

    return {r["id"]: r for r in rows}


def save_csv(name, rows):
    with (RESULTS / name).open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


methods = [
    ("Direct Inference", "direct", 12.0),
    ("AgentFlow", "agentflow", 58.4),
    ("Flow-GRPO", "agentflow-grpo", 69.6),
]

comparison = []

for method, filename, paper in methods:
    data = read_json(f"{filename}-summary.json")

    assert data["total"] == 125

    comparison.append({
        "method": method,
        "paper_accuracy_percent": paper,
        "our_em_percent": data["exact_match"] * 100,
        "correct": data["correct"],
        "total": data["total"],
        "average_turns": data.get("average_turns", 0),
        "average_searches": data.get("average_searches", 0),
        "elapsed_seconds": data["elapsed_seconds"],
        "peak_gpu_memory_gib": data["peak_gpu_memory_gib"],
    })

save_csv("comparison.csv", comparison)


# 1. Accuracy comparison
plt.figure(figsize=(8, 5))

bars = plt.bar(
    [r["method"] for r in comparison],
    [r["our_em_percent"] for r in comparison],
)

plt.bar_label(bars, fmt="%.1f%%", padding=4)
plt.ylabel("Normalized Exact Match (%)")
plt.title("Bamboogle Evaluation")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    FIGURES / "accuracy_comparison.png",
    dpi=180,
)
plt.close()


# 2. Training reward curve
training = read_json("flow-train-50-summary.json")
history = training["history"]

assert len(history) == training["steps"] == 50

steps = [r["step"] for r in history]
rewards = [r["reward"] for r in history]

moving_average = [
    mean(rewards[max(0, i - 9):i + 1])
    for i in range(len(rewards))
]

plt.figure(figsize=(9, 5))

plt.plot(
    steps, rewards,
    alpha=0.35,
    label="Round reward",
)

plt.plot(
    steps, moving_average,
    linewidth=2,
    label="10-round moving average",
)

plt.xlabel("Training round")
plt.ylabel("Mean task reward")
plt.title("Flow-GRPO Training Reward")
plt.ylim(-0.05, 1.05)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES / "training_reward.png",
    dpi=180,
)
plt.close()


# 3. Question-level comparison
base = read_predictions("agentflow-predictions.jsonl")
trained = read_predictions(
    "agentflow-grpo-predictions.jsonl"
)

assert set(base) == set(trained)

counts = {
    "both_correct": 0,
    "both_wrong": 0,
    "improved": 0,
    "regressed": 0,
}

question_comparison = []

for qid, old in base.items():
    new = trained[qid]

    assert old["question"] == new["question"]
    assert old["answers"] == new["answers"]

    old_score = int(old["exact_match"])
    new_score = int(new["exact_match"])

    if old_score == 1 and new_score == 1:
        status = "both_correct"
    elif old_score == 0 and new_score == 0:
        status = "both_wrong"
    elif new_score > old_score:
        status = "improved"
    else:
        status = "regressed"

    counts[status] += 1

    question_comparison.append({
        "id": qid,
        "question": old["question"],
        "base_prediction": old["prediction"],
        "trained_prediction": new["prediction"],
        "base_correct": old_score,
        "trained_correct": new_score,
        "status": status,
    })

save_csv(
    "question_comparison.csv",
    question_comparison,
)

assert sum(counts.values()) == 125

assert (
    counts["both_correct"] + counts["regressed"]
    == comparison[1]["correct"]
)

assert (
    counts["both_correct"] + counts["improved"]
    == comparison[2]["correct"]
)

plt.figure(figsize=(8, 5))

bars = plt.bar(
    list(counts.keys()),
    list(counts.values()),
)

plt.bar_label(bars, padding=3)
plt.ylabel("Number of questions")
plt.title("Question-level Changes after Flow-GRPO")
plt.ylim(0, 125)
plt.tight_layout()

plt.savefig(
    FIGURES / "question_transitions.png",
    dpi=180,
)
plt.close()


# 4. Training diagnostics
diagnostics = {
    "rounds": len(history),
    "total_rollouts": training["total_rollouts"],
    "mean_reward": mean(rewards),
    "first_10_mean_reward": mean(rewards[:10]),
    "last_10_mean_reward": mean(rewards[-10:]),
    "first_25_mean_reward": mean(rewards[:25]),
    "last_25_mean_reward": mean(rewards[-25:]),
    "mixed_reward_groups": sum(
        r["mixed_reward_group"] for r in history
    ),
    "zero_variance_groups": sum(
        not r["mixed_reward_group"] for r in history
    ),
    "optimizer_updates": sum(
        r["optimizer_updates"] for r in history
    ),
    "parameters_updated": training["parameters_updated"],
    "max_lora_change": training["max_lora_change"],
    "training_seconds": training["elapsed_seconds"],
    "question_transitions": counts,
}

(RESULTS / "diagnostics.json").write_text(
    json.dumps(diagnostics, indent=2),
    encoding="utf-8",
)

print("=== Part 1 Diagnostics ===")
print(json.dumps(diagnostics, indent=2))

print("\nAll analysis files generated.")
