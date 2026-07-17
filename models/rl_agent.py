import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def bin_index_to_timestep(t_idx: torch.Tensor, T: int, num_bins: int) -> torch.Tensor:
    """Map categorical bin indices to random timesteps inside each bin."""
    total_steps = max(int(T), 1)
    bins = max(int(num_bins), 1)
    t_idx = t_idx.long().clamp(0, bins - 1)

    start = (t_idx * total_steps) // bins
    end = ((t_idx + 1) * total_steps) // bins - 1
    end = torch.maximum(end, start)
    span = (end - start + 1).clamp(min=1)

    offset = (torch.rand_like(span.float()) * span.float()).long()
    return (start + offset).clamp(0, total_steps - 1)


def bin_index_to_noise_scale(
    scale_idx: torch.Tensor,
    num_bins: int,
    min_scale: float = 0.3,
    max_scale: float = 1.5,
) -> torch.Tensor:
    """Map categorical bin indices to positive forward-noise variance scales."""
    bins = max(int(num_bins), 1)
    scale_idx = scale_idx.float().clamp(0, bins - 1)
    if bins == 1:
        ratio = torch.zeros_like(scale_idx)
    else:
        ratio = scale_idx / float(bins - 1)
    return float(min_scale) + (float(max_scale) - float(min_scale)) * ratio


def diffusion_alignment_reward(diff_emb, main_emb, eps=1e-8):
    """r = -||diff - main||_2 / sqrt(d)  (per row)."""
    d = main_emb.shape[-1]
    scale = math.sqrt(d) if d > 0 else 1.0
    return -torch.norm(diff_emb - main_emb, dim=-1) / (scale + eps)


class RLStateEncoder(nn.Module):
    """State = [pre_aux_branch, struct_feat] -> MLP -> state_dim."""

    def __init__(self, emb_dim, struct_dim, state_dim=256):
        super().__init__()
        input_dim = emb_dim + struct_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, state_dim),
        )

    def encode_concat(self, x):
        return self.net(x)

    def forward(self, aux_emb, struct_feat):
        x = torch.cat([aux_emb, struct_feat], dim=-1)
        return self.encode_concat(x)


class RLPolicy(nn.Module):
    """Discrete action: pick timestep bin for one diffusion branch."""

    def __init__(self, state_dim=256, num_bins=20):
        super().__init__()
        self.num_bins = num_bins
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.logits = nn.Linear(128, num_bins)
        self.critic_head = nn.Linear(128, 1)

    def forward(self, state):
        features = self.backbone(state)
        logits = self.logits(features)
        value = self.critic_head(features).squeeze(-1)
        return logits, value

    def act(self, state):
        logits, value = self.forward(state)
        dist = torch.distributions.Categorical(logits=logits)
        action_idx = dist.sample()
        log_prob = dist.log_prob(action_idx)
        entropy = dist.entropy()
        return action_idx, log_prob, value, entropy

    def evaluate(self, state, action_idx):
        """action_idx: (N,) long with bin indices for one branch."""
        logits, value = self.forward(state)
        dist = torch.distributions.Categorical(logits=logits)
        log_prob = dist.log_prob(action_idx)
        entropy = dist.entropy()
        return log_prob, value, entropy


class PPOMemory:
    """Stores trajectory data for PPO updates."""

    def __init__(self):
        self.clear()

    def store(self, states, raw_actions, log_probs, values, rewards, dones):
        self.states.append(states)
        self.raw_actions.append(raw_actions)
        self.log_probs.append(log_probs)
        self.values.append(values)
        self.rewards.append(rewards)
        self.dones.append(dones)

    def compute_returns_and_advantages(self, gamma=0.99, gae_lambda=0.95):
        T = len(self.rewards)
        if T == 0:
            return [], []

        advantages_list = []
        returns_list = []

        same_shape = all(v.shape == self.values[0].shape for v in self.values)
        if not same_shape:
            for reward, value in zip(self.rewards, self.values):
                returns_list.append(reward)
                advantages_list.append(reward - value)
            return returns_list, advantages_list

        last_gae = torch.zeros_like(self.values[0])
        next_value = torch.zeros_like(self.values[0])

        for t in reversed(range(T)):
            mask = 1.0 - self.dones[t].float()
            delta = self.rewards[t] + gamma * next_value * mask - self.values[t]
            last_gae = delta + gamma * gae_lambda * mask * last_gae
            advantages_list.insert(0, last_gae)
            returns_list.insert(0, last_gae + self.values[t])
            next_value = self.values[t]

        return returns_list, advantages_list

    def clear(self):
        self.states = []
        self.raw_actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []


def ppo_update(policy, memory, optimizer, state_encoder=None, clip_eps=0.2, ppo_epochs=4,
               entropy_coef=0.001, vf_coef=0.5, gamma=0.99, gae_lambda=0.95):
    if len(memory.rewards) == 0:
        return

    returns_list, advantages_list = memory.compute_returns_and_advantages(
        gamma, gae_lambda
    )

    old_states = torch.cat(memory.states, dim=0)
    old_raw_actions = torch.cat(memory.raw_actions, dim=0)
    old_log_probs = torch.cat(memory.log_probs, dim=0).detach()
    returns = torch.cat(returns_list, dim=0).detach()
    advantages = torch.cat(advantages_list, dim=0).detach()

    adv_mean = advantages.mean()
    adv_std = advantages.std() + 1e-8
    advantages = (advantages - adv_mean) / adv_std
    for _ in range(ppo_epochs):
        state_t = old_states
        if state_encoder is not None:
            state_t = state_encoder.encode_concat(state_t)
        new_log_prob, value, entropy = policy.evaluate(state_t, old_raw_actions)
        ratio = torch.exp(new_log_prob - old_log_probs)

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()

        value_loss = F.mse_loss(value, returns)

        loss = actor_loss + vf_coef * value_loss - entropy_coef * entropy.mean()

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)
        optimizer.step()

    memory.clear()
