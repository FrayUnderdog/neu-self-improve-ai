
# Warehouse states and their grid coordinates.
STATES = {
    "S0": (0, 0),
    "S1": (1, 0),
    "S2": (1, 1),
    "S3": (1, 2),
    "G": (0, 2),
}

# Map coordinates back to state IDs.
COORD_TO_STATE = {
    position: state
    for state, position in STATES.items()
}

# Each action changes the robot's row and column.
ACTIONS = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}

START_STATE = "S0"
TERMINAL_STATE = "G"

STEP_REWARD = -1
GAMMA = 0.9


def step(state, action):
    """Return the next state and reward."""

    # The terminal state has no outgoing actions.
    if state == TERMINAL_STATE:
        raise ValueError("Episode has already ended.")

    row, col = STATES[state]
    dr, dc = ACTIONS[action]

    next_position = (row + dr, col + dc)

    # If the destination is invalid, stay in the current state.
    next_state = COORD_TO_STATE.get(next_position, state)

    return next_state, STEP_REWARD


def build_transitions():
    """Generate the complete deterministic MDP model."""

    transitions = []

    for state in STATES:
        if state == TERMINAL_STATE:
            continue

        for action in ACTIONS:
            next_state, reward = step(state, action)

            transitions.append({
                "state_id": state,
                "action_id": action,
                "next_state_id": next_state,
                "reward": reward,
                "probability": 1.0,
            })

    return transitions


if __name__ == "__main__":
    transitions = build_transitions()

    print("Warehouse MDP")
    print("Number of states:", len(STATES))
    print("Number of actions:", len(ACTIONS))
    print("Number of transitions:", len(transitions))

    print("\nTransition Table:")

    for t in transitions:
        print(
            f"{t['state_id']} --{t['action_id']}--> "
            f"{t['next_state_id']}, reward={t['reward']}"
        )

    # Verify representative transitions.
    assert step("S0", "down") == ("S1", -1)
    assert step("S0", "right") == ("S0", -1)
    assert step("S0", "up") == ("S0", -1)
    assert step("S3", "up") == ("G", -1)

    assert len(transitions) == 16

    print("\nAll MDP checks passed.")
