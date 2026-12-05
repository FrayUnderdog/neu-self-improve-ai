import json
import sys

from collections import deque
from warehouse_env import WarehouseEnv
from schema import EnvironmentConfig


# MiniGrid direction order: East, South, West, North.
DIRECTIONS = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def validate_config(config):

    # Check the structure and field types.
    config = EnvironmentConfig.model_validate(
        config
    ).model_dump()

    w, h = config["width"], config["height"]

    if not (5 <= w <= 11 and 5 <= h <= 11):
        raise ValueError("Invalid grid size.")

    if config["max_steps"] != 100:
        raise ValueError("max_steps must be 100.")

    if config["agent"]["direction"] not in range(4):
        raise ValueError("Invalid agent direction.")

    keys = config["keys"]
    doors = config["doors"]

    # Limit the first version to one key-door pair.
    if len(keys) != len(doors) or len(keys) > 1:
        raise ValueError("Invalid number of keys or doors.")

    if doors:
        if not doors[0]["locked"]:
            raise ValueError("Door must be locked.")

        if keys[0]["color"] != "yellow":
            raise ValueError("Key must be yellow.")

        if doors[0]["color"] != "yellow":
            raise ValueError("Door must be yellow.")

    if config["mission"] != (
        "Reach the destination in the warehouse."
    ):
        raise ValueError("Invalid mission.")

    # Collect all object positions.
    positions = [
        config["agent"]["position"],
        config["goal"]
    ]

    positions += config["walls"]
    positions += [k["position"] for k in keys]
    positions += [d["position"] for d in doors]

    occupied = set()

    for pos in positions:

        if len(pos) != 2:
            raise ValueError("Invalid coordinate.")

        x, y = pos

        # Objects cannot be placed on boundary walls.
        if not (1 <= x < w - 1 and 1 <= y < h - 1):
            raise ValueError(f"Out of bounds: {pos}")

        if (x, y) in occupied:
            raise ValueError(f"Overlapping objects: {pos}")

        occupied.add((x, y))

    return config


def shortest_solution(config, allow_unlock=True):

    w, h = config["width"], config["height"]

    walls = {tuple(p) for p in config["walls"]}
    goal = tuple(config["goal"])

    key = (
        tuple(config["keys"][0]["position"])
        if config["keys"] else None
    )

    door = (
        tuple(config["doors"][0]["position"])
        if config["doors"] else None
    )

    x, y = config["agent"]["position"]
    direction = config["agent"]["direction"]

    # State: position, direction, key possession, door state.
    start = (x, y, direction, False, False)

    queue = deque([(start, [])])
    visited = {start}

    while queue:

        state, path = queue.popleft()
        x, y, d, has_key, door_open = state

        if (x, y) == goal:
            return path

        if len(path) >= config["max_steps"]:
            continue

        dx, dy = DIRECTIONS[d]
        front = (x + dx, y + dy)

        # Turning does not change the robot's position.
        candidates = [
            ((x, y, (d - 1) % 4, has_key, door_open), 0),
            ((x, y, (d + 1) % 4, has_key, door_open), 1)
        ]

        # Move forward if the destination is accessible.
        nx, ny = front

        if (
            1 <= nx < w - 1
            and 1 <= ny < h - 1
            and front not in walls
            and (front != key or has_key)
            and (front != door or door_open)
        ):
            candidates.append(
                ((nx, ny, d, has_key, door_open), 2)
            )

        # A key can be picked up from the front cell.
        if front == key and not has_key:
            candidates.append(
                ((x, y, d, True, door_open), 3)
            )

        # Unlock the door only when holding the key.
        if (
            allow_unlock
            and front == door
            and has_key
            and not door_open
        ):
            candidates.append(
                ((x, y, d, has_key, True), 5)
            )

        for next_state, action in candidates:

            if next_state not in visited:
                visited.add(next_state)

                queue.append(
                    (next_state, path + [action])
                )

    return None


def evaluate(config):

    config = validate_config(config)

    # Find a solution using the abstract search model.
    actions = shortest_solution(config)

    if actions is None:
        raise ValueError("Environment is unsolvable by BFS.")

    if len(actions) >= config["max_steps"]:
        raise ValueError("Insufficient action budget.")

    # Reject decorative doors that can be bypassed.
    if config["doors"]:
        bypass = shortest_solution(
            config,
            allow_unlock=False
        )

        if bypass is not None:
            raise ValueError("The locked door can be bypassed.")

    # Replay the solution inside the real MiniGrid environment.
    env = WarehouseEnv(config)

    try:
        obs, info = env.reset(seed=42)

        total_reward = 0
        terminated = False

        for action in actions:

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward

            if terminated or truncated:
                break

        success = (
            terminated
            and tuple(env.agent_pos) == tuple(config["goal"])
            and total_reward > 0
        )

        if not success:
            raise ValueError("MiniGrid replay failed.")

        # Return measured results instead of LLM estimates.
        return {
            "solvable": True,
            "solution_steps": len(actions),
            "grid_size": config["width"] * config["height"],
            "obstacle_count": len(config["walls"]),
            "locked_door_count": len(config["doors"]),
            "reward": round(float(total_reward), 4),
            "solution": actions
        }

    finally:
        env.close()


if __name__ == "__main__":

    with open(sys.argv[1]) as f:
        config = json.load(f)

    print(json.dumps(evaluate(config), indent=2))