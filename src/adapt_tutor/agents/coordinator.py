"""
Coordinator Agent: The "Boss" of the tutoring team.

=== What does the Coordinator do? ===

The Coordinator makes the BIG decisions:
  "Should we teach something new? Practice? Review? Test?"

It's like a teacher planning a lesson in real-time:
  - Student is struggling → "Let's review the basics"
  - Student is doing well → "Let's try something harder"
  - Student seems bored → "Let's do something different"
  - We need data → "Let's give a quick assessment"

=== How does it learn? ===

It uses PPO (Proximal Policy Optimization) to learn from experience.
Over many tutoring sessions, it discovers patterns like:
  - "Start new concepts with TEACH, then PRACTICE_EASY, then PRACTICE_MEDIUM"
  - "If accuracy drops below 50%, switch to REVIEW"
  - "Struggling students need more EXPLAIN actions"
  - "Don't do too many ASSESS in a row (students get test anxiety)"

=== Why is this the most important agent? ===

The Coordinator controls the FLOW of the tutoring session. Even if we
have perfect questions and hints, a bad session flow will waste time
and frustrate the student. Think of it as the director of a movie —
the actors (other agents) are great, but without good direction,
the movie falls flat.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Optional

from adapt_tutor.agents.base_agent import BaseAgent
from adapt_tutor.rl.ppo import PPO
from adapt_tutor.environment.tutoring_env import TutorAction


class CoordinatorAgent(BaseAgent):
    """
    Uses PPO to learn optimal tutoring strategies.

    State → Action mapping:
      Student state (mastery, engagement, recent performance)
      → Tutoring action (teach, practice, review, assess, explain)
    """

    def __init__(
        self,
        obs_size: int = 24,
        num_actions: int = 7,
        hidden_sizes: tuple[int, ...] = (128, 64),
        learning_rate: float = 3e-4,
        device: str = "cpu",
        **ppo_kwargs,
    ):
        super().__init__(name="Coordinator")

        self.ppo = PPO(
            obs_size=obs_size,
            num_actions=num_actions,
            hidden_sizes=hidden_sizes,
            learning_rate=learning_rate,
            device=device,
            **ppo_kwargs,
        )

        # Action names for logging
        self.action_names = [a.name for a in TutorAction]

        # Episode tracking
        self.current_obs: Optional[np.ndarray] = None
        self.episode_actions: list[int] = []
        self.episode_rewards: list[float] = []

    def observe(self, state: dict[str, Any]) -> None:
        """Store the current observation."""
        self.current_obs = state.get("observation")

    def act(self, state: dict[str, Any]) -> int:
        """
        Choose a tutoring action using the learned PPO policy.

        The PPO network looks at the student state and outputs
        probabilities for each action. It then samples from those
        probabilities (so there's some randomness = exploration).

        Returns:
            action: Integer 0-6 corresponding to a TutorAction
        """
        obs = state.get("observation", self.current_obs)
        if obs is None:
            raise ValueError("No observation available. Call observe() first.")

        action, log_prob, value = self.ppo.select_action(obs)

        # Store for learning
        self.ppo.store_transition(
            obs=obs,
            action=action,
            reward=0.0,  # Will be updated later
            log_prob=log_prob,
            value=value,
            done=False,
        )

        self.episode_actions.append(action)
        self.step_count += 1

        return action

    def update(self, state: dict[str, Any], action: Any, result: dict[str, Any]) -> None:
        """
        Update the stored reward for the last action.

        The reward comes from the environment after the action is executed.
        We update the buffer entry that was created in act().
        """
        reward = result.get("reward", 0.0)
        done = result.get("done", False)

        # Update the last buffer entry with the actual reward and done flag
        if len(self.ppo.buffer.rewards) > 0:
            self.ppo.buffer.rewards[-1] = reward
            self.ppo.buffer.dones[-1] = float(done)

        self.episode_rewards.append(reward)

    def train(self, last_obs: np.ndarray) -> dict:
        """
        Run one PPO update cycle.

        Called after collecting enough experience (typically at the end
        of an episode or after N steps).

        Returns:
            Training statistics
        """
        if len(self.ppo.buffer) == 0:
            return {}
        return self.ppo.update(last_obs)

    def get_action_distribution(self, obs: np.ndarray) -> dict[str, float]:
        """Get the probability distribution over actions (for visualization)."""
        probs = self.ppo.get_action_probs(obs)
        return {name: float(p) for name, p in zip(self.action_names, probs)}

    def reset(self) -> None:
        """Reset for new episode."""
        super().reset()
        self.episode_actions.clear()
        self.episode_rewards.clear()
        self.current_obs = None

    def save(self, path: str):
        self.ppo.save(path)

    def load(self, path: str):
        self.ppo.load(path)