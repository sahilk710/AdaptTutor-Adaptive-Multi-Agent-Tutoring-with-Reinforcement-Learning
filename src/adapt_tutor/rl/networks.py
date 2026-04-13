"""
Neural Networks for our RL agents.

=== What are neural networks doing here? ===

A neural network is like a very flexible formula. Instead of writing
"if mastery < 0.3 then teach, else practice" (rigid rules), we let
the network LEARN the formula from experience.

The network takes the student's state as input and outputs:
  - Policy (Actor): probabilities for each action ("70% chance I should teach")
  - Value (Critic): "How good is this situation?" (used for training)

=== Why Actor-Critic? ===

Think of a movie set:
  - Actor: decides what to do (the policy)
  - Critic: judges how good the scene was (the value function)

The Critic helps the Actor learn faster by providing feedback:
"That was a good scene!" or "That was terrible, try something different."

This is more efficient than learning from just rewards (which are sparse).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class ActorCritic(nn.Module):
    """
    Combined Actor-Critic network for PPO.

    Architecture:
      Input (24 features) → Shared layers → Actor head (7 actions)
                                          → Critic head (1 value)

    The shared layers learn useful features that both the actor and critic
    can use. This is more efficient than two separate networks.
    """

    def __init__(
        self,
        obs_size: int = 24,
        num_actions: int = 7,
        hidden_sizes: tuple[int, ...] = (128, 64),
    ):
        super().__init__()

        # === SHARED FEATURE EXTRACTOR ===
        # These layers learn to understand the student state
        layers = []
        prev_size = obs_size
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.Tanh(),  # Tanh works well for RL (bounded output)
            ])
            prev_size = hidden_size

        self.shared = nn.Sequential(*layers)

        # === ACTOR HEAD (Policy) ===
        # Outputs probability of each action
        # "Given this student state, what should I do?"
        self.actor = nn.Linear(prev_size, num_actions)

        # === CRITIC HEAD (Value) ===
        # Outputs a single number: "How good is this state?"
        # "Given this student state, how much reward can I expect?"
        self.critic = nn.Linear(prev_size, 1)

        # Initialize weights (important for stable training)
        self._init_weights()

    def _init_weights(self):
        """
        Careful weight initialization.

        Why? Bad initial weights can make the network output extreme values,
        causing training to fail. Orthogonal initialization is standard for RL.
        """
        for module in self.shared:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)

        # Actor: small initial weights → nearly uniform action probabilities
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.constant_(self.actor.bias, 0.0)

        # Critic: standard initialization
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.constant_(self.critic.bias, 0.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: observation → (action_logits, state_value)

        Args:
            obs: State observation tensor of shape (batch, obs_size)

        Returns:
            action_logits: Raw scores for each action (before softmax)
            value: Estimated value of the state
        """
        features = self.shared(obs)
        action_logits = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return action_logits, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get action, log probability, entropy, and value for PPO.

        If action is None: sample a new action from the policy
        If action is provided: compute log_prob for that action (used in training)

        Returns:
            action: The selected action
            log_prob: Log probability of the action
            entropy: Policy entropy (measures exploration)
            value: State value estimate
        """
        logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy, value


class ContextualBanditNetwork(nn.Module):
    """
    Neural network for contextual bandits (Thompson Sampling).

    This network learns to predict: given the student's context (their
    current knowledge state), what's the probability of success for
    each question type?

    Think of it as learning: "For a student who's 60% mastered in algebra,
    medium-difficulty procedural questions have a 75% success rate."

    The key difference from the Actor-Critic: this network predicts
    OUTCOMES (will the student get it right?) rather than choosing
    ACTIONS (what should I do?). The Thompson Sampling algorithm
    uses these predictions to make exploration-aware decisions.
    """

    def __init__(
        self,
        context_size: int = 8,
        num_arms: int = 9,
        hidden_size: int = 32,
    ):
        super().__init__()

        # Predicts success probability for each arm given context
        self.network = nn.Sequential(
            nn.Linear(context_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_arms),
            nn.Sigmoid(),  # Output is a probability (0 to 1)
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.network:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """
        Predict success probability for each arm.

        Args:
            context: Student context features (batch, context_size)

        Returns:
            probs: Predicted success probability per arm (batch, num_arms)
        """
        return self.network(context)