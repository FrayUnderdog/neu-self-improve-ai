import gymnasium as gym
import minigrid
from PIL import Image

# Create a simple 5x5 navigation environment.
env = gym.make(
    "MiniGrid-Empty-5x5-v0",
    render_mode="rgb_array",
    max_steps=100
)

# Initialize the environment and start an episode.
obs, info = env.reset(seed=42)

# Access the underlying environment for debugging.
base_env = env.unwrapped

print("=== Initial Environment ===")
print("Mission:", obs["mission"])
print("Agent position:", base_env.agent_pos)
print("Agent direction:", obs["direction"])
print("Observation shape:", obs["image"].shape)
print("Action space:", env.action_space)

# Save the initial environment as an image.
Image.fromarray(env.render()).save("initial.png")

# A predefined sequence of actions.
actions = [2, 2, 1, 2, 2]

total_reward = 0

print("\n=== Start Episode ===")

for step, action in enumerate(actions, start=1):

    # Execute an action and receive environment feedback.
    obs, reward, terminated, truncated, info = env.step(action)

    total_reward += reward

    print(
        f"Step {step}: "
        f"action={action}, "
        f"position={base_env.agent_pos}, "
        f"direction={obs['direction']}, "
        f"reward={reward:.3f}, "
        f"terminated={terminated}, "
        f"truncated={truncated}"
    )

    # Stop when the episode ends or reaches its limit.
    if terminated or truncated:
        break

print("\nTotal reward:", total_reward)

# Save the final environment.
Image.fromarray(env.render()).save("final.png")

env.close()