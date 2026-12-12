# Extracted from Week 7 assignment_04.ipynb; training algorithm unchanged.
import random
import time
import numpy as np
import gymnasium as gym
from gymnasium.spaces.utils import flatten, flatdim
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
DEVICE = torch.device("cpu")
HIDDEN_DIM = 64
GAMMA = 0.99
SEEDS = [42, 123, 2026]
torch.set_num_threads(1)
def set_seed(seed):
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

ENV_CONFIGS = {'CartPole-v1': {}, 'Acrobot-v1': {}, 'FrozenLake-v1': {'map_name': '4x4', 'is_slippery': False}, 'CliffWalking-v1': {'max_episode_steps': 300}, 'Blackjack-v1': {}}

def make_env(env_id):
    """Create an environment with predefined settings."""
    return gym.make(env_id, **ENV_CONFIGS[env_id])

def get_env_dimensions(env):
    """Get the input and output dimensions of the policy."""
    state_dim = flatdim(env.observation_space)
    action_dim = env.action_space.n
    return (state_dim, action_dim)

def encode_state(env, state):
    """Convert an observation into a float tensor."""
    encoded = flatten(env.observation_space, state)
    return torch.as_tensor(encoded, dtype=torch.float32, device=DEVICE)

class PolicyNetwork(nn.Module):

    def __init__(self, state_dim, action_dim, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, action_dim))

    def forward(self, state):
        """Return unnormalized action logits."""
        return self.network(state)

    def distribution(self, state):
        """Construct a categorical action distribution."""
        logits = self.forward(state)
        return Categorical(logits=logits)

    def sample_action(self, state):
        """Sample an action and retain its log probability."""
        dist = self.distribution(state)
        action = dist.sample()
        return (action.item(), dist.log_prob(action))

class ValueNetwork(nn.Module):

    def __init__(self, state_dim, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, state):
        """Return the estimated value of the state."""
        return self.network(state).squeeze(-1)

PPO_CONFIG = {'learning_rate': 0.0003, 'gamma': GAMMA, 'gae_lambda': 0.95, 'clip_epsilon': 0.2, 'rollout_steps': 1024, 'update_epochs': 4, 'minibatch_size': 64, 'value_coef': 0.5, 'entropy_coef': 0.01, 'max_grad_norm': 0.5}

@torch.no_grad()
def collect_rollout(env, policy, value_net, state, episode_reward=0.0, episode_steps=0, rollout_steps=1024, max_episodes=None):
    """Collect transitions using a fixed policy."""
    buffer = {'states': [], 'actions': [], 'rewards': [], 'values': [], 'next_values': [], 'old_log_probs': [], 'terminated': [], 'dones': []}
    completed_rewards = []
    completed_steps = []
    for _ in range(rollout_steps):
        state_tensor = encode_state(env, state)
        action, log_prob = policy.sample_action(state_tensor)
        value = value_net(state_tensor)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        if terminated:
            next_value = 0.0
        else:
            next_tensor = encode_state(env, next_state)
            next_value = value_net(next_tensor).item()
        buffer['states'].append(state_tensor)
        buffer['actions'].append(action)
        buffer['rewards'].append(float(reward))
        buffer['values'].append(value.item())
        buffer['next_values'].append(next_value)
        buffer['old_log_probs'].append(log_prob.item())
        buffer['terminated'].append(terminated)
        buffer['dones'].append(done)
        episode_reward += reward
        episode_steps += 1
        state = next_state
        if done:
            completed_rewards.append(float(episode_reward))
            completed_steps.append(episode_steps)
            state, _ = env.reset()
            episode_reward = 0.0
            episode_steps = 0
            if max_episodes is not None and len(completed_rewards) >= max_episodes:
                break
    buffer['states'] = torch.stack(buffer['states'])
    buffer['actions'] = torch.tensor(buffer['actions'], dtype=torch.long, device=DEVICE)
    for key in ['rewards', 'values', 'next_values', 'old_log_probs']:
        buffer[key] = torch.tensor(buffer[key], dtype=torch.float32, device=DEVICE)
    for key in ['terminated', 'dones']:
        buffer[key] = torch.tensor(buffer[key], dtype=torch.bool, device=DEVICE)
    return (buffer, state, episode_reward, episode_steps, completed_rewards, completed_steps)

def compute_gae(rewards, values, next_values, terminated, dones, gamma=0.99, gae_lambda=0.95):
    """Compute advantages and value targets using GAE."""
    advantages = torch.zeros_like(rewards)
    bootstrap_mask = (~terminated).float()
    continuation_mask = (~dones).float()
    deltas = rewards + gamma * next_values * bootstrap_mask - values
    gae = 0.0
    for t in reversed(range(len(rewards))):
        gae = deltas[t] + gamma * gae_lambda * continuation_mask[t] * gae
        advantages[t] = gae
    returns = advantages + values
    return (advantages, returns)

def clipped_surrogate(ratios, advantages, clip_epsilon=0.2):
    """Compute the clipped surrogate objective."""
    surr1 = ratios * advantages
    surr2 = torch.clamp(ratios, 1 - clip_epsilon, 1 + clip_epsilon) * advantages
    return torch.min(surr1, surr2)

def ppo_update(policy, value_net, optimizer, buffer, advantages, returns, config):
    """Update the policy and value network using PPO."""
    states = buffer['states']
    actions = buffer['actions']
    old_log_probs = buffer['old_log_probs'].detach()
    advantages = advantages.detach()
    returns = returns.detach()
    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-08)
    batch_size = len(actions)
    clip_epsilon = config['clip_epsilon']
    minibatch_size = config['minibatch_size']
    parameters = list(policy.parameters()) + list(value_net.parameters())
    actor_losses = []
    critic_losses = []
    entropy_values = []
    total_losses = []
    for _ in range(config['update_epochs']):
        indices = torch.randperm(batch_size, device=states.device)
        for start in range(0, batch_size, minibatch_size):
            mb = indices[start:start + minibatch_size]
            mb_states = states[mb]
            mb_actions = actions[mb]
            mb_advantages = advantages[mb]
            mb_returns = returns[mb]
            dist = policy.distribution(mb_states)
            new_log_probs = dist.log_prob(mb_actions)
            ratios = torch.exp(new_log_probs - old_log_probs[mb])
            actor_loss = -clipped_surrogate(ratios, mb_advantages, clip_epsilon).mean()
            predicted_values = value_net(mb_states).reshape(-1)
            critic_loss = F.mse_loss(predicted_values, mb_returns)
            entropy = dist.entropy().mean()
            loss = actor_loss + config['value_coef'] * critic_loss - config['entropy_coef'] * entropy
            if not torch.isfinite(loss):
                raise ValueError('Non-finite PPO loss.')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, config['max_grad_norm'])
            optimizer.step()
            actor_losses.append(actor_loss.item())
            critic_losses.append(critic_loss.item())
            entropy_values.append(entropy.item())
            total_losses.append(loss.item())
    with torch.no_grad():
        final_dist = policy.distribution(states)
        final_log_probs = final_dist.log_prob(actions)
        log_ratio = final_log_probs - old_log_probs
        final_ratios = torch.exp(log_ratio)
        approx_kl = (final_ratios - 1 - log_ratio).mean().item()
        clip_fraction = ((final_ratios - 1).abs() > clip_epsilon).float().mean().item()
    return {'actor_loss': float(np.mean(actor_losses)), 'critic_loss': float(np.mean(critic_losses)), 'entropy': float(np.mean(entropy_values)), 'total_loss': float(np.mean(total_losses)), 'approx_kl': approx_kl, 'clip_fraction': clip_fraction, 'gradient_updates': len(total_losses)}

def train_ppo(env_id, episodes=300, seed=42, config=None):
    """Train PPO on a Gymnasium environment."""
    config = PPO_CONFIG.copy() if config is None else config.copy()
    set_seed(seed)
    env = make_env(env_id)
    state, _ = env.reset(seed=seed)
    state_dim, action_dim = get_env_dimensions(env)
    policy = PolicyNetwork(state_dim, action_dim).to(DEVICE)
    value_net = ValueNetwork(state_dim).to(DEVICE)
    optimizer = torch.optim.Adam(list(policy.parameters()) + list(value_net.parameters()), lr=config['learning_rate'])
    rewards = []
    steps = []
    update_history = []
    episode_reward = 0.0
    episode_steps = 0
    total_steps = 0
    start_time = time.perf_counter()
    try:
        while len(rewards) < episodes:
            remaining_episodes = episodes - len(rewards)
            buffer, state, episode_reward, episode_steps, completed_rewards, completed_steps = collect_rollout(env, policy, value_net, state, episode_reward, episode_steps, rollout_steps=config['rollout_steps'], max_episodes=remaining_episodes)
            total_steps += len(buffer['actions'])
            rewards.extend(completed_rewards)
            steps.extend(completed_steps)
            advantages, returns = compute_gae(rewards=buffer['rewards'], values=buffer['values'], next_values=buffer['next_values'], terminated=buffer['terminated'], dones=buffer['dones'], gamma=config['gamma'], gae_lambda=config['gae_lambda'])
            stats = ppo_update(policy, value_net, optimizer, buffer, advantages, returns, config)
            stats['completed_episodes'] = len(rewards)
            stats['total_steps'] = total_steps
            update_history.append(stats)
    finally:
        env.close()
    elapsed_time = time.perf_counter() - start_time
    return {'environment': env_id, 'algorithm': 'PPO', 'seed': seed, 'rewards': rewards, 'steps': steps, 'training_time': elapsed_time, 'total_steps': total_steps, 'update_history': update_history, 'policy': policy, 'value_net': value_net}

EXPERIMENT_CONFIGS = {'CartPole-v1': {'episodes': 600, 'smooth_window': 30}, 'Acrobot-v1': {'episodes': 300, 'smooth_window': 20}, 'FrozenLake-v1': {'episodes': 1000, 'smooth_window': 50}, 'CliffWalking-v1': {'episodes': 300, 'smooth_window': 20}, 'Blackjack-v1': {'episodes': 3000, 'smooth_window': 100}}
