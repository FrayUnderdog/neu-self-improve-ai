import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path("../results/search_r1")

FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def read_csv(filename):
    with (ROOT / filename).open() as f:
        return list(csv.DictReader(f))


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=180)
    plt.close()
    print("Saved:", FIGURES / name)


# 1. Paper baseline comparison.
rows = read_csv("baseline_comparison.csv")

labels = [r["method"] for r in rows]
x = list(range(len(rows)))

plt.figure(figsize=(8, 5))

plt.bar(
    [i - 0.18 for i in x],
    [float(r["paper_em_percent"]) for r in rows],
    width=0.36,
    label="Paper",
)

plt.bar(
    [i + 0.18 for i in x],
    [float(r["our_em_percent"]) for r in rows],
    width=0.36,
    label="Replication",
)

plt.xticks(x, labels)
plt.ylabel("Exact Match (%)")
plt.title("Search-R1 Baseline Replication")
plt.legend()

save("baseline_comparison.png")


# 2. Final accuracy and answer rate.
rows = read_csv("final_evaluation.csv")
labels = [r["method"].upper() for r in rows]

plt.figure(figsize=(7, 5))

plt.bar(
    labels,
    [float(r["em_percent"]) for r in rows],
)

plt.ylabel("Exact Match (%)")
plt.title("Bamboogle: Self-trained Models")

save("final_accuracy.png")


plt.figure(figsize=(7, 5))

plt.bar(
    labels,
    [float(r["answer_rate_percent"]) for r in rows],
)

plt.ylim(0, 105)
plt.ylabel("Valid Answer Rate (%)")
plt.title("Answer Format Reliability")

save("answer_rate.png")


# 3. Generation efficiency.
plt.figure(figsize=(7, 5))

plt.bar(
    labels,
    [float(r["average_model_tokens"]) for r in rows],
)

plt.ylabel("Average Generated Tokens")
plt.title("Generation Length Comparison")

save("generation_length.png")


# 4. Training reward moving average.
plt.figure(figsize=(9, 5))

for method in ["grpo", "ppo"]:
    data = json.loads(
        (ROOT / f"{method}-train-100-summary.json").read_text()
    )

    logs = [
        r for r in data["log_history"]
        if "reward" in r
    ]

    rewards = [r["reward"] for r in logs]

    window = 10

    moving_average = [
        mean(rewards[max(0, i-window+1):i+1])
        for i in range(len(rewards))
    ]

    plt.plot(
        range(1, len(rewards)+1),
        moving_average,
        label=method.upper(),
    )

plt.xlabel("Rollout Round")
plt.ylabel("Mean Task Reward")
plt.ylim(0, 1)
plt.title("Training Reward (10-round Moving Average)")
plt.legend()

save("training_reward.png")

print("\nAll figures generated.")
