from database import engine, tables
from mdp import GAMMA, START_STATE

from policy_evaluation import (
    load_model,
    load_policy,
    evaluate_policy,
    save_snapshot,
    print_values,
)

MAX_ITERATIONS = 100

ARROWS = {
    "up": "↑",
    "down": "↓",
    "left": "←",
    "right": "→",
}


def improve_policy(Q, old_policy):
    """Construct a greedy policy from action values."""

    new_policy = {}

    for state, action_values in Q.items():

        # Find the highest action value.
        best_value = max(action_values.values())

        # Identify all equally good actions.
        best_actions = [
            action
            for action, value in action_values.items()
            if value == best_value
        ]

        # Keep the old deterministic action if it is
        # still optimal, avoiding unnecessary changes.
        old_action = max(
            old_policy[state],
            key=old_policy[state].get,
        )

        if (
            old_policy[state][old_action] == 1.0
            and old_action in best_actions
        ):
            best_action = old_action
        else:
            best_action = sorted(best_actions)[0]

        # Assign probability 1 to the best action.
        new_policy[state] = {
            action: float(action == best_action)
            for action in action_values
        }

    return new_policy


def save_policy(conn, name, policy):
    """Persist a new policy and its action probabilities."""

    result = conn.execute(
        tables["policy"].insert().values(name=name)
    )

    policy_id = result.inserted_primary_key[0]

    rows = [
        {
            "policy_id": policy_id,
            "state_id": state,
            "action_id": action,
            "probability": probability,
        }
        for state, actions in policy.items()
        for action, probability in actions.items()
    ]

    conn.execute(
        tables["policy_probability"].insert(),
        rows,
    )

    return policy_id


def print_policy(policy):
    """Display action probabilities for each state."""

    for state in sorted(policy):

        actions = policy[state]

        best_action = max(actions, key=actions.get)

        if actions[best_action] == 1.0:
            print(
                f"{state}: "
                f"{ARROWS[best_action]} {best_action}"
            )
        else:
            print(f"{state}: {actions}")


def main():

    history = []

    with engine.begin() as conn:

        # Load the environment and initial random policy.
        states, terminals, transitions = load_model(conn)

        policy_id = 1
        policy = load_policy(conn, policy_id)

        # Create a new experiment run.
        result = conn.execute(
            tables["run"].insert().values(
                algorithm="policy_iteration",
                gamma=GAMMA,
                status="running",
            )
        )

        run_id = result.inserted_primary_key[0]

        previous_V = None

        for iteration in range(MAX_ITERATIONS):

            print(f"\n=== Iteration {iteration} ===")
            print("Target Policy ID:", policy_id)

            # Step 1: Evaluate the current policy.
            V, Q, sweeps, delta = evaluate_policy(
                states,
                terminals,
                transitions,
                policy,
            )

            # Verify that values do not decrease
            # after a policy improvement.
            if previous_V is not None:
                for state in states:
                    assert V[state] >= previous_V[state] - 1e-7

            # Step 2: Build a greedy policy.
            new_policy = improve_policy(Q, policy)

            # Step 3: Check whether the policy has changed.
            stable = new_policy == policy

            changed_states = sum(
                new_policy[state] != policy[state]
                for state in policy
            )

            # Reuse the existing policy ID when stable.
            if stable:
                greedy_policy_id = policy_id
            else:
                greedy_policy_id = save_policy(
                    conn,
                    name=f"run_{run_id}_greedy_{iteration + 1}",
                    policy=new_policy,
                )

            # Step 4: Save the evaluation checkpoint.
            snapshot_id = save_snapshot(
                conn,
                run_id=run_id,
                iteration=iteration,
                policy_id=policy_id,
                V=V,
                Q=Q,
                sweeps=sweeps,
                delta=delta,
                greedy_policy_id=greedy_policy_id,
            )

            history.append({
                "iteration": iteration,
                "start_value": V[START_STATE],
                "sweeps": sweeps,
                "changed_states": changed_states,
            })

            print("Evaluation sweeps:", sweeps)
            print(f"Start value: {V[START_STATE]:.6f}")
            print("Changed states:", changed_states)
            print("Greedy Policy ID:", greedy_policy_id)
            print("Snapshot ID:", snapshot_id)
            print("Policy stable:", stable)

            # Step 5: Stop when no action changes.
            if stable:

                conn.execute(
                    tables["run"].update()
                    .where(tables["run"].c.id == run_id)
                    .values(status="converged")
                )

                break

            previous_V = V

            policy = new_policy
            policy_id = greedy_policy_id

        else:
            raise RuntimeError(
                "Policy iteration did not converge."
            )

        # Validate the known optimal solution.
        expected_values = {
            "S0": -3.439,
            "S1": -2.71,
            "S2": -1.9,
            "S3": -1.0,
            "G": 0.0,
        }

        expected_actions = {
            "S0": "down",
            "S1": "right",
            "S2": "right",
            "S3": "up",
        }

        for state, expected in expected_values.items():
            assert abs(V[state] - expected) < 1e-7

        for state, action in expected_actions.items():
            assert policy[state][action] == 1.0

    print("\n=== Final Results ===")
    print("Run ID:", run_id)
    print("Policy iterations:", len(history))

    print("\nOptimal Policy:")
    print_policy(policy)

    print_values(V, Q)

    initial_value = history[0]["start_value"]
    final_value = history[-1]["start_value"]

    improvement = final_value - initial_value
    percentage = improvement / abs(initial_value) * 100

    print("\nPerformance Summary:")
    print(f"Initial start value: {initial_value:.6f}")
    print(f"Final start value: {final_value:.6f}")
    print(f"Return improvement: {improvement:.6f}")
    print(f"Discounted cost reduction: {percentage:.2f}%")

    print("\nAll policy iteration checks passed.")


if __name__ == "__main__":
    main()
