"""
PPO (Proximal Policy Optimization) Implementation.

=== PPO in Plain English ===

Imagine you're learning to cook. After each meal, you think:
  "What should I change next time?"

A naive approach: "The pasta was terrible, so I'll COMPLETELY change the recipe!"
→ This is unstable. You might make it worse.

PPO approach: "The pasta was terrible, but I'll only change a LITTLE bit at a time."
→ This is stable. Gradual improvements, never huge mistakes.

=== How PPO Works (4 steps) ===

1. COLLECT: Run the current policy for a while, collecting:
   - States (what the tutor saw)
   - Actions (what the tutor did)
   - Rewards (how well it worked)

2. ADVANTAGE: For each action, calculate "how much better was this action
   than average?" This is the "advantage" — positive means good, negative means bad.

3. CLIP: Update the policy, but CLIP the update so it can't be too large.
   This is the key innovation of PPO — it prevents catastrophic updates.
   The clipping formula: min(ratio * advantage, clip(ratio, 1-ε, 1+ε) * advantage)
   where ε is usually 0.2 (at most 20% change).

4. REPEAT: Go back to step 1 with the improved policy.

=== Why PPO for the Coordinator? ===

The Coordinator makes sequential decisions (action after action in a session).
PPO is designed for exactly this: learning good sequential strategies through
trial and error. It's the same algorithm used to train ChatGPT's behavior!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from adapt_tutor.rl.networks import ActorCritic


@dataclass
class RolloutBuffer:
    """
    Stores experiences collected during one rollout (data collection phase).

    Think of this as a notebook where the tutor writes down:
    "I was in state X, I did Y, I got reward Z, then I ended up in state W."

    After collecting enough experiences, we use this notebook to update
    the policy (learn from experience).
    """

    observations: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    log_probs: list = field(default_factory=list)
    values: list = field(default_factory=list)
    dones: list = field(default_factory=list)

    # Computed during processing
    advantages: Optional[np.ndarray] = None
    returns: Optional[np.ndarray] = None

    def add(self, obs, action, reward, log_prob, value, done):
        """Record one step of experience."""
        self.observations.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)

    def clear(self):
        """Clear the buffer for next rollout."""
        self.observations.clear()
        self.actions.clear()
        self.rewards.clear()
        self.log_probs.clear()
        self.values.clear()
        self.dones.clear()
        self.advantages = None
        self.returns = None

    def __len__(self):
        return len(self.observations)

    def compute_gae(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ):
        """
        Compute Generalized Advantage Estimation (GAE).

        === GAE in Plain English ===

        "How much better was my action compared to what I expected?"

        Without GAE: We'd just use raw rewards, which are noisy.
        With GAE: We smooth out the noise using a weighted average of
                  short-term and long-term advantage estimates.

        It's like getting grades: instead of judging a student by one test
        (noisy), you average their recent tests (smoother, more accurate).

        gamma: How much to value future rewards (0.99 = care about the future)
        gae_lambda: How much to smooth (0.95 = mostly smooth, some detail)
        """
        rewards = np.array(self.rewards)
        values = np.array(self.values)
        dones = np.array(self.dones)

        num_steps = len(rewards)
        advantages = np.zeros(num_steps)
        last_gae = 0.0

        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                next_value = last_value
                next_non_terminal = 1.0 - dones[t]
            else:
                next_value = values[t + 1]
                next_non_terminal = 1.0 - dones[t]

            # TD error: how much better was the actual reward than expected?
            delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]

            # GAE: exponentially weighted average of TD errors
            advantages[t] = last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae

        self.advantages = advantages
        self.returns = advantages + values  # returns = advantages + values

    def get_batches(self, batch_size: int):
        """
        Split the buffer into random mini-batches for training.

        Why mini-batches? Training on all data at once can be unstable.
        Random mini-batches give better gradient estimates.
        """
        indices = np.arange(len(self))
        np.random.shuffle(indices)

        obs = np.array(self.observations)
        actions = np.array(self.actions)
        log_probs = np.array(self.log_probs)

        for start in range(0, len(self), batch_size):
            end = start + batch_size
            batch_idx = indices[start:end]

            yield {
                "observations": torch.FloatTensor(obs[batch_idx]),
                "actions": torch.LongTensor(actions[batch_idx]),
                "old_log_probs": torch.FloatTensor(log_probs[batch_idx]),
                "advantages": torch.FloatTensor(self.advantages[batch_idx]),
                "returns": torch.FloatTensor(self.returns[batch_idx]),
            }


class PPO:
    """
    Proximal Policy Optimization algorithm.

    This is the "brain" of our Coordinator Agent. It learns which
    tutoring actions to take by collecting experience and gradually
    improving its policy.

    Key hyperparameters:
    - learning_rate: How fast to learn (too high = unstable, too low = slow)
    - clip_epsilon: How much the policy can change per update (safety limit)
    - entropy_coef: How much to encourage exploration (trying new things)
    - gamma: How much to value future rewards (patience)
    """

    def __init__(
        self,
        obs_size: int = 24,
        num_actions: int = 7,
        hidden_sizes: tuple[int, ...] = (128, 64),
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        n_epochs: int = 10,
        batch_size: int = 64,
        device: str = "cpu",
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.device = torch.device(device)

        # Create the neural network
        self.network = ActorCritic(obs_size, num_actions, hidden_sizes).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)

        # Experience buffer
        self.buffer = RolloutBuffer()

        # Training statistics
        self.total_updates = 0
        self.training_stats: list[dict] = []

    def select_action(self, obs: np.ndarray) -> tuple[int, float, float]:
        """
        Select an action given the current observation.

        Returns:
            action: The chosen action (0-6)
            log_prob: Log probability of the action (for training)
            value: Estimated value of the state (for training)
        """
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action, log_prob, _, value = self.network.get_action_and_value(obs_tensor)

        return action.item(), log_prob.item(), value.item()

    def store_transition(self, obs, action, reward, log_prob, value, done):
        """Store one step of experience in the buffer."""
        self.buffer.add(obs, action, reward, log_prob, value, done)

    def update(self, last_obs: np.ndarray) -> dict:
        """
        Update the policy using collected experience.

        This is where the actual learning happens. Steps:
        1. Compute advantages (how good was each action?)
        2. For each epoch, for each mini-batch:
           a. Compute new action probabilities
           b. Compute the ratio: new_prob / old_prob
           c. Clip the ratio (PPO's key trick!)
           d. Update the network to maximize clipped advantage

        Returns:
            Training statistics (loss values, etc.)
        """
        # Step 1: Compute advantages using GAE
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(last_obs).unsqueeze(0).to(self.device)
            _, last_value = self.network(obs_tensor)
            last_value = last_value.item()

        self.buffer.compute_gae(last_value, self.gamma, self.gae_lambda)

        # Normalize advantages (standard practice — reduces variance)
        advantages = self.buffer.advantages
        if len(advantages) > 1:
            self.buffer.advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Step 2: Multiple epochs of mini-batch updates
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_batches = 0

        for epoch in range(self.n_epochs):
            for batch in self.buffer.get_batches(self.batch_size):
                obs_b = batch["observations"].to(self.device)
                act_b = batch["actions"].to(self.device)
                old_logp_b = batch["old_log_probs"].to(self.device)
                adv_b = batch["advantages"].to(self.device)
                ret_b = batch["returns"].to(self.device)

                # Get new action probabilities and values
                _, new_logp, entropy, new_value = self.network.get_action_and_value(obs_b, act_b)

                # === PPO CLIPPED OBJECTIVE ===
                # ratio = π_new(a|s) / π_old(a|s)
                ratio = torch.exp(new_logp - old_logp_b)

                # Clipped ratio (the safety mechanism!)
                clipped_ratio = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon)

                # Policy loss = -min(ratio * advantage, clipped_ratio * advantage)
                policy_loss = -torch.min(ratio * adv_b, clipped_ratio * adv_b).mean()

                # Value loss (how accurate is our state value prediction?)
                value_loss = nn.functional.mse_loss(new_value, ret_b)

                # Entropy bonus (encourages exploration)
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    + self.entropy_coef * entropy_loss
                )

                # Backpropagation
                self.optimizer.zero_grad()
                loss.backward()

                # Gradient clipping (prevents exploding gradients)
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)

                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += (-entropy_loss).item()
                num_batches += 1

        # Clear buffer for next rollout
        self.buffer.clear()
        self.total_updates += 1

        stats = {
            "policy_loss": total_policy_loss / max(num_batches, 1),
            "value_loss": total_value_loss / max(num_batches, 1),
            "entropy": total_entropy / max(num_batches, 1),
            "total_updates": self.total_updates,
        }
        self.training_stats.append(stats)
        return stats

    def get_action_probs(self, obs: np.ndarray) -> np.ndarray:
        """Get action probabilities for visualization/analysis."""
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, _ = self.network(obs_tensor)
            probs = torch.softmax(logits, dim=-1)
        return probs.cpu().numpy().squeeze()

    def save(self, path: str):
        """Save model weights."""
        torch.save({
            "network_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "total_updates": self.total_updates,
            "training_stats": self.training_stats,
        }, path)

    def load(self, path: str):
        """Load model weights."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.network.load_state_dict(checkpoint["network_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.total_updates = checkpoint["total_updates"]
        self.training_stats = checkpoint.get("training_stats", [])