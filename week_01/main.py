import argparse
import json

from datetime import datetime
from pathlib import Path

from designer import EnvironmentDesigner
from validator import evaluate


MAX_RETRIES = 5
MIN_IMPROVEMENT = 3


# A simple hand-written baseline environment.
BASELINE = {
    "name": "baseline",
    "width": 5,
    "height": 5,
    "max_steps": 100,
    "agent": {
        "position": [1, 1],
        "direction": 0
    },
    "goal": [3, 3],
    "walls": [],
    "keys": [],
    "doors": [],
    "mission": "Reach the destination in the warehouse.",
    "hint": "Move towards the destination."
}


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


def run_designer_loop(rounds):

    designer = EnvironmentDesigner()

    # Keep each experiment in a separate directory.
    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = Path("results") / run_id
    output_dir.mkdir(parents=True)

    # Evaluate the initial environment.
    baseline_metrics = evaluate(BASELINE)

    memory = [{
        "level": 0,
        "config": BASELINE,
        "metrics": baseline_metrics
    }]

    save_json(output_dir / "level_00.json", BASELINE)
    save_json(output_dir / "memory.json", memory)

    print("Baseline:", baseline_metrics["solution_steps"])

    # Generate increasingly complex environments.
    for level in range(1, rounds + 1):

        previous_steps = memory[-1]["metrics"]["solution_steps"]
        target_steps = previous_steps + MIN_IMPROVEMENT

        # Introduce a mandatory locked door from level 2.
        require_door = level >= 2

        feedback = ""
        accepted = False

        print(f"\n=== Generating Level {level} ===")
        print("Target solution steps:", target_steps)

        for attempt in range(1, MAX_RETRIES + 1):

            config = None

            try:
                config = designer.generate(
                    level=level,
                    memory=memory,
                    min_steps=target_steps,
                    require_door=require_door,
                    feedback=feedback
                )

                metrics = evaluate(config)

                # Enforce the task dependency requirement.
                expected_doors = 1 if require_door else 0

                if metrics["locked_door_count"] != expected_doors:
                    raise ValueError(
                        "Incorrect locked door count."
                    )

                # Accept only strictly harder environments.
                if metrics["solution_steps"] < target_steps:
                    raise ValueError(
                        f"Solution is too short: "
                        f"{metrics['solution_steps']} steps. "
                        f"Required: {target_steps}."
                    )

            except ValueError as error:

                # Return validation feedback to the designer.
                feedback = str(error)

                print(f"Attempt {attempt}: REJECTED")
                print("Reason:", feedback)

                save_json(
                    output_dir /
                    f"rejected_{level}_{attempt}.json",
                    {
                        "config": config,
                        "error": feedback
                    }
                )

                continue

            # Store only accepted environments in memory.
            record = {
                "level": level,
                "config": config,
                "metrics": metrics
            }

            memory.append(record)

            save_json(
                output_dir / f"level_{level:02d}.json",
                config
            )

            save_json(
                output_dir / "memory.json",
                memory
            )

            print(f"Attempt {attempt}: ACCEPTED")
            print("Solution steps:", metrics["solution_steps"])
            print("Reward:", metrics["reward"])

            accepted = True
            break

        # Stop safely if no valid harder environment was found.
        if not accepted:
            print("Retry budget exhausted. Stopping.")
            break

    print("\n=== Generation Summary ===")

    for record in memory:

        print(
            f"Level {record['level']}: "
            f"{record['metrics']['solution_steps']} steps"
        )

    print("Results saved to:", output_dir)

    if len(memory) - 1 < rounds:
        print("Generation partially completed.")
    else:
        print("All requested levels generated successfully.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rounds",
        type=int,
        choices=[1, 2, 3],
        default=3
    )

    args = parser.parse_args()

    run_designer_loop(args.rounds)