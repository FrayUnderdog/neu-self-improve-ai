import json
from pathlib import Path

from PIL import Image
from warehouse_env import WarehouseEnv


# Load the environment specification.
with open("configs/warehouse_01.json") as f:
    config = json.load(f)

env = WarehouseEnv(config)
obs, info = env.reset(seed=42)

Path("results").mkdir(exist_ok=True)

# Save the initial environment.
Image.fromarray(env.render()).save(
    "results/warehouse_initial.png"
)

print("=== Warehouse Environment ===")
print("Mission:", obs["mission"])
print("Agent position:", env.agent_pos)
print("Direction:", env.agent_dir)

# Use named actions instead of magic numbers.
A = env.actions

# A manually designed solution for this specific map.
actions = [
    A.forward,
    A.right,
    A.pickup,
    A.forward,
    A.forward,
    A.left,
    A.toggle,
    A.forward,
    A.forward,
    A.forward,
    A.right,
    A.forward,
    A.forward
]

total_reward = 0
success = False

for i, action in enumerate(actions, start=1):

    obs, reward, terminated, truncated, info = env.step(action)

    total_reward += reward

    carrying = (
        env.carrying.type
        if env.carrying is not None
        else None
    )

    print(
        f"Step {i:02d}: "
        f"{action.name:8s} "
        f"pos={tuple(env.agent_pos)}, "
        f"dir={env.agent_dir}, "
        f"carrying={carrying}, "
        f"reward={reward:.3f}"
    )

    if terminated or truncated:
        success = (
            terminated
            and tuple(env.agent_pos) == tuple(config["goal"])
        )
        break

print("\n=== Result ===")
print("Success:", success)
print("Steps:", env.step_count)
print("Total reward:", round(total_reward, 3))

Image.fromarray(env.render()).save(
    "results/warehouse_final.png"
)

env.close()