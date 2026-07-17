import torch
import torch.nn as nn
import torch.nn.functional as F


def sanitize_tensor(x):
    return torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)


def normalize_advantages(advantages, eps=1e-8):
    advantages = sanitize_tensor(advantages)
    if advantages.numel() <= 1:
        return torch.zeros_like(advantages)

    adv_mean = advantages.mean()
    adv_std = advantages.std(unbiased=False)
    if not torch.isfinite(adv_std) or adv_std.item() < eps:
        return torch.zeros_like(advantages)

    return sanitize_tensor((advantages - adv_mean) / (adv_std + eps))


def build_interest_state(interest_embeddings):
    interest_embeddings = sanitize_tensor(interest_embeddings)
    pooled_embedding = interest_embeddings.mean(dim=0)
    pooled_embedding = F.normalize(pooled_embedding.unsqueeze(0), dim=-1, eps=1e-8).squeeze(0)
    return sanitize_tensor(pooled_embedding)


def apply_action_to_embeddings(interest_embeddings, action, action_scale=0.25):
    interest_embeddings = sanitize_tensor(interest_embeddings)
    action = sanitize_tensor(action)
    scale = 1.0 + action_scale * torch.tanh(action)
    transformed = interest_embeddings * scale.unsqueeze(0)
    transformed = sanitize_tensor(transformed)
    return F.normalize(transformed, dim=-1, eps=1e-8)


class InterestGraphPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, init_log_std=-0.5):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.critic_head = nn.Linear(hidden_dim, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(init_log_std)))

    def forward(self, state):
        state = sanitize_tensor(state)
        feat = self.backbone(state)
        feat = sanitize_tensor(feat)
        mean = sanitize_tensor(self.actor_mean(feat))
        value = sanitize_tensor(self.critic_head(feat).squeeze(-1))
        return mean, value

    def _distribution(self, state):
        mean, value = self.forward(state)
        log_std = torch.clamp(self.log_std, min=-5.0, max=2.0)
        std = log_std.exp().unsqueeze(0).expand_as(mean)
        std = sanitize_tensor(std).clamp_min(1e-6)
        dist = torch.distributions.Normal(mean, std)
        return dist, value

    def act(self, state):
        dist, value = self._distribution(state)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, value, entropy

    def evaluate(self, state, action):
        dist, value = self._distribution(state)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, value, entropy


class PPOMemory:
    def __init__(self):
        self.clear()

    def store(self, states, actions, log_probs, values, rewards, dones):
        self.states.append(states)
        self.actions.append(actions)
        self.log_probs.append(log_probs)
        self.values.append(values)
        self.rewards.append(rewards)
        self.dones.append(dones)

    def compute_returns_and_advantages(self, gamma=0.99, gae_lambda=0.95):
        if len(self.rewards) == 0:
            return [], []

        returns_list = []
        advantages_list = []
        last_gae = torch.zeros_like(self.values[0])
        next_value = torch.zeros_like(self.values[0])

        for t in reversed(range(len(self.rewards))):
            mask = 1.0 - self.dones[t].float()
            delta = self.rewards[t] + gamma * next_value * mask - self.values[t]
            last_gae = delta + gamma * gae_lambda * mask * last_gae
            advantages_list.insert(0, last_gae)
            returns_list.insert(0, last_gae + self.values[t])
            next_value = self.values[t]

        return returns_list, advantages_list

    def clear(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []


def ppo_update(
    policy,
    memory,
    optimizer,
    clip_eps=0.2,
    ppo_epochs=4,
    entropy_coef=0.01,
    vf_coef=0.5,
    gamma=0.99,
    gae_lambda=0.95,
):
    if len(memory.rewards) == 0:
        return

    returns_list, advantages_list = memory.compute_returns_and_advantages(gamma, gae_lambda)
    states = sanitize_tensor(torch.stack(memory.states))
    actions = sanitize_tensor(torch.stack(memory.actions))
    old_log_probs = sanitize_tensor(torch.stack(memory.log_probs).detach())
    returns = sanitize_tensor(torch.stack(returns_list).detach())
    advantages = sanitize_tensor(torch.stack(advantages_list).detach())

    advantages = normalize_advantages(advantages)

    for _ in range(ppo_epochs):
        for t in range(states.shape[0]):
            new_log_prob, value, entropy = policy.evaluate(states[t], actions[t])
            new_log_prob = sanitize_tensor(new_log_prob)
            value = sanitize_tensor(value)
            entropy = sanitize_tensor(entropy)
            ratio = torch.exp(new_log_prob - old_log_probs[t])
            ratio = sanitize_tensor(ratio).clamp(0.0, 10.0)
            surr1 = ratio * advantages[t]
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages[t]
            actor_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(value, returns[t])
            loss = actor_loss + vf_coef * value_loss - entropy_coef * entropy.mean()
            loss = sanitize_tensor(loss)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()

    memory.clear()
