from sqlalchemy import select

from database import engine, tables
from mdp import GAMMA

THETA = 1e-9
MAX_SWEEPS = 10000


def load_model(conn):
    """Load states and transitions from the database."""

    state_rows = conn.execute(
        select(tables["state"])
    ).mappings().all()

    states = [row["id"] for row in state_rows]

    terminal_states = {
        row["id"]
        for row in state_rows
        if row["is_terminal"]
    }

    # transitions[state][action] = (next_state, reward)
    transitions = {}

    rows = conn.execute(
        select(tables["transition"])
    ).mappings()

    for row in rows:
        state = row["state_id"]
        action = row["action_id"]

        transitions.setdefault(state, {})[action] = (
            row["next_state_id"],
            row["reward"],
        )

    return states, terminal_states, transitions


def load_policy(conn, policy_id):
    """Load action probabilities for a given policy."""

    table = tables["policy_probability"]

    rows = conn.execute(
        select(table).where(
            table.c.policy_id == policy_id
        )
    ).mappings()

    # policy[state][action] = probability
    policy = {}

    for row in rows:
        state = row["state_id"]
        action = row["action_id"]

        policy.setdefault(state, {})[action] = (
            row["probability"]
        )

    return policy


def calculate_q_values(transitions, V, gamma):
    """Calculate Q(s, a) for a deterministic MDP."""

    Q = {}

    for state, actions in transitions.items():

        Q[state] = {}

        for action, (next_state, reward) in actions.items():

            # Immediate reward + discounted future value.
            Q[state][action] = (
                reward + gamma * V[next_state]
            )

    return Q


def evaluate_policy(
    states,
    terminal_states,
    transitions,
    policy,
    gamma=GAMMA,
    theta=THETA,
):
    """Estimate V and Q for a fixed policy."""

    # Start with zero value for every state.
    V = {state: 0.0 for state in states}

    for sweep in range(1, MAX_SWEEPS + 1):

        # Use the previous sweep's values for all updates.
        new_V = {}

        # Calculate action values using the current V.
        Q = calculate_q_values(transitions, V, gamma)

        for state in states:

            if state in terminal_states:
                new_V[state] = 0.0
                continue

            # Bellman expectation equation:
            # V(s) = sum of pi(a|s) * Q(s,a).
            new_V[state] = sum(
                probability * Q[state][action]
                for action, probability
                in policy[state].items()
            )

        # Measure the largest change across all states.
        delta = max(
            abs(new_V[state] - V[state])
            for state in states
        )

        V = new_V

        # Stop when the value function converges.
        if delta < theta:

            # Recalculate Q using the final converged V.
            Q = calculate_q_values(
                transitions, V, gamma
            )

            return V, Q, sweep, delta

    raise RuntimeError("Policy evaluation did not converge.")


def save_snapshot(
    conn,
    run_id,
    iteration,
    policy_id,
    V,
    Q,
    sweeps,
    delta,
    greedy_policy_id=None,
):
    """Persist one evaluation checkpoint."""

    # Create a snapshot for the evaluated policy.
    result = conn.execute(
        tables["snapshot"].insert().values(
            run_id=run_id,
            iteration=iteration,
            target_policy_id=policy_id,
            greedy_policy_id=greedy_policy_id,
            evaluation_sweeps=sweeps,
            max_delta=delta,
        )
    )

    snapshot_id = result.inserted_primary_key[0]

    # Store one value for each state.
    conn.execute(
        tables["state_value"].insert(),
        [
            {
                "snapshot_id": snapshot_id,
                "state_id": state,
                "value": value,
            }
            for state, value in V.items()
        ],
    )

    # Store one value for each state-action pair.
    conn.execute(
        tables["action_value"].insert(),
        [
            {
                "snapshot_id": snapshot_id,
                "state_id": state,
                "action_id": action,
                "value": value,
            }
            for state, actions in Q.items()
            for action, value in actions.items()
        ],
    )

    return snapshot_id


def print_values(V, Q):
    """Display state values and action values."""

    print("\nState Values:")

    for state in sorted(V):
        print(f"{state}: {V[state]:.6f}")

    print("\nAction Values:")

    print(
        f"{'State':<8}"
        f"{'Up':>12}"
        f"{'Down':>12}"
        f"{'Left':>12}"
        f"{'Right':>12}"
    )

    for state in sorted(Q):
        values = Q[state]

        print(
            f"{state:<8}"
            f"{values['up']:>12.6f}"
            f"{values['down']:>12.6f}"
            f"{values['left']:>12.6f}"
            f"{values['right']:>12.6f}"
        )


def main():

    policy_id = 1

    with engine.begin() as conn:

        states, terminals, transitions = load_model(conn)

        policy = load_policy(conn, policy_id)

        # Evaluate the initial uniform random policy.
        V, Q, sweeps, delta = evaluate_policy(
            states,
            terminals,
            transitions,
            policy,
        )

        # Verify important mathematical properties.
        assert V["G"] == 0.0
        assert len(V) == 5
        assert sum(len(actions) for actions in Q.values()) == 16

        for state in policy:

            expected_value = sum(
                probability * Q[state][action]
                for action, probability
                in policy[state].items()
            )

            assert abs(V[state] - expected_value) < 1e-8

        # Record this experiment.
        result = conn.execute(
            tables["run"].insert().values(
                algorithm="iterative_policy_evaluation",
                gamma=GAMMA,
                status="converged",
            )
        )

        run_id = result.inserted_primary_key[0]

        snapshot_id = save_snapshot(
            conn,
            run_id=run_id,
            iteration=0,
            policy_id=policy_id,
            V=V,
            Q=Q,
            sweeps=sweeps,
            delta=delta,
        )

    print("Policy Evaluation Results")
    print("Policy: uniform")
    print("Gamma:", GAMMA)
    print("Evaluation sweeps:", sweeps)
    print(f"Final delta: {delta:.10e}")

    print_values(V, Q)

    print("\nRun ID:", run_id)
    print("Snapshot ID:", snapshot_id)
    print("All policy evaluation checks passed.")


if __name__ == "__main__":
    main()
