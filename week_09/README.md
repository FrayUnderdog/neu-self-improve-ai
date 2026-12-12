# INFO7375 Final Project: AgentFlow and Weight-Space Programming

## Scope

This project implements small-budget AgentFlow/Flow-GRPO experiments, a transfer study on Enigmata, one-shot weight-space programming, and a token-level PPO trainer for generating neural-network weights. The experiments were executed on Modal CPU/A100 containers except for the local CPU WeightCode reproduction.

## Part 1 — AgentFlow replication

| Method | Paper EM (%) | Our EM (%) | Correct |
| --- | --- | --- | --- |
| Direct Qwen | 12.0 | 8.0 | 10/125 |
| AgentFlow | 58.4 | 25.6 | 32/125 |
| Flow-GRPO | 69.6 | 24.8 | 31/125 |

The table summarizes the recorded Bamboogle evaluation results and the published AgentFlow results. The adapted implementation uses Qwen2.5-7B-Instruct, four roles, Wikipedia retrieval, a shared backbone and planner-only LoRA. Training used 50 groups of four rollouts. There were 10 mixed-reward groups and 20 optimizer updates. This was a small-budget adaptation, not an exact reproduction of the paper's search stack, training scale, or scores. The trained adapter did not improve over our AgentFlow baseline. The exact model revision was not recorded for the original AgentFlow baseline evaluation; subsequent Flow-GRPO training used a pinned model revision.

## Part 2 — Generalization to logical reasoning

Dataset: Enigmata Knights and Knaves (2025 release), three-way strict label accuracy. The cleaned train/validation/test sizes are 500/100/150. 950 overlapping training records and 3 duplicate questions were removed; exact-question and normalized-scenario overlap checks were zero. The benchmark release is from 2025; some underlying puzzles may be older.

| Method | Easy (%) | Medium (%) | Hard (%) | Overall (%) | Correct | Valid labels (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Direct Qwen | 2.00 | 54.00 | 2.00 | 19.33 | 29 | 100.00 |
| AgentFlow Base | 46.00 | 28.00 | 24.00 | 32.67 | 49 | 96.00 |
| Part 1 Adapter | 44.00 | 30.00 | 18.00 | 30.67 | 46 | 96.00 |
| Part 2 Adapter | 34.00 | 32.00 | 18.00 | 28.00 | 42 | 92.67 |

Majority-class accuracy: 44.00%. Ground truth: {'Contradiction': 66, 'Entailment': 56, 'Unknown': 28}. AgentFlow improves over direct inference by 13.33 percentage points. Neither adapter improves over AgentFlow Base; neither establishes positive transfer. Part 2 vs Base: 16 corrected and 23 regressed predictions. None of the four methods exceeds the descriptive majority baseline.

Training used 50 groups, 200 rollouts, 22 mixed-reward groups and 44 optimizer updates. First 10 vs remaining 40 group mean rewards: 7.50% vs 23.12%. Different questions were sampled, so this does not establish causal improvement.

![Part 2 test accuracy](results/final-report/part2_accuracy.svg)

![Part 2 reward history](results/final-report/part2_training_reward.svg)

## Part 3 — One-shot weight generation

The generator is **GPT-6.2 High**, not Astra. This is a substitute-model experiment, pending instructor acceptance. The first five tasks shared one independent chat without PPO scores or evaluation feedback; manual chat model identity and absence of tool use are not independently verified. The sixth environment was selected based on a peer presentation and evaluated independently. PPO and generated policies were evaluated using matched seeds within each environment; scores are not comparable across environments. The first five PPO baselines used one training seed and limited episode budgets. HalfCheetah used continuous-action PPO (Stable-Baselines3), 500,000 requested timesteps, and its own matched actor architecture. Generated weights were parsed as numeric sparse tensors, not executed as arbitrary code. Formatting-only recovery preserved the original generated weight values.

| Environment | PPO mean | PPO std | Generated mean | Generated std | Winner |
| --- | --- | --- | --- | --- | --- |
| CartPole-v1 | 191.0900 | 48.0774 | 500.0000 | 0.0000 | LLM |
| Acrobot-v1 | -144.5700 | 40.2227 | -90.2800 | 29.8434 | LLM |
| FrozenLake-v1 | 0.0200 | 0.1407 | 1.0000 | 0.0000 | LLM |
| CliffWalking-v1 | -61.3200 | 51.2662 | -13.0000 | 0.0000 | LLM |
| Blackjack-v1 | -0.2500 | 0.9252 | -0.0100 | 0.9374 | LLM |
| HalfCheetah-v5 | 665.5274 | 898.1897 | -160.2317 | 187.8562 | PPO |

LLM wins on five original tasks; PPO wins on HalfCheetah. This identifies a counterexample under our protocol, not a universal advantage of either method.

### Token-level PPO trainer

Qwen2.5-7B-Instruct + rank-8 LoRA, separate value head, clipped PPO and GAE. The inner policy is built from scratch from constrained digits (five quantized weight values) and receives no gradient updates. Actual game returns provide terminal rewards. Eight training and four held-out tasks were designed; two training tasks were used in the single-step smoke run. Four generated weight sequences, two optimizer updates, and nonzero actor/critic parameter changes were observed. The four evaluation tasks use distinct game configurations and 16 evaluation seeds each.

- Max LoRA change: 4.0014864e-05; max critic change: 0.00020013368.
- Held-out normalized reward: 0.03759375 before and 0.03759375 after.
- The one-step experiment verifies the training loop, not a performance gain.

![WSP held-out reward](results/final-report/wsp_heldout_reward.svg)

## Extra credit — WeightCode SCAN

Official repository: https://github.com/Gen-Verse/WeightCode (commit `297c24db4b63c09a78d3552ac5f90865eaf95c9a`). We reran the published program on CPU, without using an LLM to regenerate the program. The official evaluator reported 0.0% -> 99.8% for 2,568 new commands and 99.6% -> 99.6% for 1,000 old commands. 257 of 803,975 weights (0.03197%) changed. The rebuilt network matched the published network hash. This is reproduction of the released program, not independent discovery of a weight program.

![SCAN results](results/final-report/scan_accuracy.svg)

## Reproduction entry points

Run from `week_09` with the course Modal workspace and dependencies configured. Use new run names/volumes for new experiments rather than overwriting original checkpoints. These are source entry points; review the scripts' CLI and configuration before rerunning.

- `modal_app.py`: Part 1 AgentFlow evaluation and Flow-GRPO training.
- `modal_part2.py`: `train_logic`, `evaluate_logic`.
- `modal_wsp.py`: `baseline`, `evaluate_weights` (requires saved generated responses).
- `modal_sixth.py`: `train`, `evaluate` (requires saved sixth response).
- `modal_wsp_trainer.py`: `check`, `train`.
- WeightCode repository: `uv sync --locked` and `uv run weightcode reproduce scan`.
- `finalize_week09.py`: collect and verify saved results, build figures and the experiment report (no GPU).

## Experimental scope and reproducibility

The experiments use small samples, single training seeds, finite training budgets, a simplified search/tool stack, and strict answer matching. Training reward improvements do not imply test performance improvements. Part 3 uses a substitute frontier model and a quantized linear inner policy for the trainer; its results should not be labeled an exact Astra replication. The SCAN result uses the authors' released program. Checkpoints and full audit logs are retained in course Modal volumes and local results. No claim is made about instructor acceptance or extra-credit points.
