"""
Thompson Sampling with Contextual Bandits for Question Selection.

=== The Multi-Armed Bandit Problem (simple version) ===

Imagine a casino with 9 slot machines. Each machine has a different
(unknown) probability of paying out. You have limited pulls.
Goal: maximize your total winnings.

The dilemma:
  - EXPLOIT: Keep pulling the machine that's been paying best so far
  - EXPLORE: Try other machines — maybe one is even better!

This is exactly our question selection problem:
  - 9 "machines" = 9 question types (3 difficulties × 3 question types)
  - "Payout" = student answers correctly AND learns
  - We want to find the BEST question type for each student

=== Why "Contextual"? ===

Regular bandits: same probabilities for everyone.
Contextual bandits: probabilities depend on the CONTEXT (who's the student?).

A hard problem might be great for an advanced student but terrible for a
beginner. The "context" is the student's current knowledge state.

=== Thompson Sampling ===

Thompson Sampling is an elegant exploration strategy:
1. For each arm, maintain a probability distribution (Beta distribution)
   representing our UNCERTAINTY about how good it is
2. SAMPLE from each distribution randomly
3. Pick the arm with the highest sample

The magic: uncertain arms (less data) → wider distribution → more likely
to get a high sample → more likely to be explored. As we collect data,
the distribution narrows → we naturally exploit the best arm.

It's like: "I THINK chocolate ice cream is best, but I'm not sure about
the pistachio since I've only tried it once. Let me try pistachio again."
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from typing import Optional
from dataclasses import dataclass, field

from adapt_tutor.rl.networks import ContextualBanditNetwork


@dataclass
class ArmStats:
    """
    Statistics for one bandit arm (one question type).

    Uses Beta distribution: Beta(alpha, beta)
    - alpha = number of successes + 1 (prior)
    - beta = number of failures + 1 (prior)
    - Mean = alpha / (alpha + beta)
    - Higher alpha → more confident it's good
    - Higher beta → more confident it's bad
    """
    alpha: float = 1.0  # successes + prior
    beta: float = 1.0   # failures + prior
    pulls: int = 0       # total times selected

    @property
    def mean(self) -> float:
        """Expected success probability."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def uncertainty(self) -> float:
        """Standard deviation — how uncertain are we?"""
        a, b = self.alpha, self.beta
        return np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))

    def sample(self, rng: np.random.RandomState) -> float:
        """Sample from the Beta distribution (the core of Thompson Sampling)."""
        return rng.beta(self.alpha, self.beta)

    def update(self, reward: float):
        """Update after observing a reward (0 or 1)."""
        self.alpha += reward
        self.beta += (1 - reward)
        self.pulls += 1


class ThompsonSampling:
    """
    Pure Thompson Sampling without neural network (simpler baseline).

    Maintains one Beta distribution per arm. Good when we don't need
    to generalize across different contexts.
    """

    def __init__(self, num_arms: int = 9, seed: Optional[int] = None):
        self.num_arms = num_arms
        self.rng = np.random.RandomState(seed)
        self.arms = [ArmStats() for _ in range(num_arms)]
        self.history: list[dict] = []

    def select_arm(self) -> int:
        """
        Select an arm using Thompson Sampling.

        For each arm, sample from its Beta distribution, then pick
        the arm with the highest sample. Uncertain arms have wider
        distributions, so they naturally get explored more.
        """
        samples = [arm.sample(self.rng) for arm in self.arms]
        return int(np.argmax(samples))

    def update(self, arm: int, reward: float):
        """Update the selected arm based on the outcome."""
        self.arms[arm].update(reward)
        self.history.append({"arm": arm, "reward": reward})

    def get_arm_stats(self) -> list[dict]:
        """Get statistics for all arms (for visualization)."""
        return [
            {
                "arm": i,
                "mean": arm.mean,
                "uncertainty": arm.uncertainty,
                "pulls": arm.pulls,
                "alpha": arm.alpha,
                "beta": arm.beta,
            }
            for i, arm in enumerate(self.arms)
        ]


class ContextualThompsonSampling:
    """
    Contextual Thompson Sampling with neural network.

    This is the ADVANCED version that considers the student's context
    (knowledge state) when selecting questions.

    How it works:
    1. A neural network predicts success probability for each arm
       given the current context
    2. We add noise proportional to our UNCERTAINTY (less data = more noise)
    3. We pick the arm with the highest noisy prediction

    The neural network learns patterns like:
    "Students with high mastery in prerequisites tend to succeed on
    medium-difficulty procedural questions for this concept."

    This is better than pure Thompson Sampling because it can GENERALIZE:
    if it learns that struggling students do poorly on hard questions,
    it applies that knowledge to ALL struggling students, not just
    the ones it's seen before.
    """

    def __init__(
        self,
        context_size: int = 8,
        num_arms: int = 9,
        hidden_size: int = 32,
        learning_rate: float = 0.01,
        seed: Optional[int] = None,
        device: str = "cpu",
    ):
        self.num_arms = num_arms
        self.context_size = context_size
        self.rng = np.random.RandomState(seed)
        self.device = torch.device(device)

        # Neural network for predicting success probabilities
        self.network = ContextualBanditNetwork(
            context_size, num_arms, hidden_size
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)

        # Per-arm statistics (for uncertainty estimation)
        self.arm_stats = [ArmStats() for _ in range(num_arms)]

        # Experience buffer for training the network
        self.experience_buffer: list[tuple[np.ndarray, int, float]] = []
        self.update_frequency = 10
        self.total_steps = 0

        # Training stats
        self.training_stats: list[dict] = []

    def get_context(
        self,
        estimated_mastery: np.ndarray,
        concept_id: int,
        engagement: float,
        recent_accuracy: float,
    ) -> np.ndarray:
        """
        Build the context vector from student state.

        The context captures the key information about the student's
        current situation that affects which question type will work best.

        Context features (8 total):
        0: Mastery of current concept
        1: Average mastery of prerequisites
        2: Average mastery overall
        3: Engagement level
        4: Recent accuracy (last 5 questions)
        5: Concept difficulty tier (normalized)
        6: Number of concepts mastered (normalized)
        7: Variance in mastery (how uneven is knowledge?)
        """
        from adapt_tutor.environment.knowledge_graph import KnowledgeGraph
        kg = KnowledgeGraph()

        concept_mastery = estimated_mastery[concept_id]
        prereqs = kg.get_prerequisites(concept_id)
        prereq_mastery = np.mean([estimated_mastery[p] for p in prereqs]) if prereqs else 1.0
        overall_mastery = np.mean(estimated_mastery)
        tier = kg.get_concept(concept_id).difficulty_tier / 3.0
        num_mastered = np.mean(estimated_mastery >= 0.7)
        mastery_var = np.var(estimated_mastery)

        context = np.array([
            concept_mastery,
            prereq_mastery,
            overall_mastery,
            engagement,
            recent_accuracy,
            tier,
            num_mastered,
            mastery_var,
        ], dtype=np.float32)

        return context

    def select_arm(self, context: np.ndarray) -> int:
        """
        Select a question type using contextual Thompson Sampling.

        Steps:
        1. Neural network predicts base success probability for each arm
        2. Add noise based on uncertainty (less data = more noise)
        3. Pick the arm with the highest noisy prediction

        This balances:
        - Using what we've learned (network predictions)
        - Exploring uncertain options (noise from uncertainty)
        """
        # Get network predictions
        context_tensor = torch.FloatTensor(context).unsqueeze(0).to(self.device)
        with torch.no_grad():
            predicted_probs = self.network(context_tensor).cpu().numpy().squeeze()

        # Add Thompson Sampling noise
        samples = np.zeros(self.num_arms)
        for i in range(self.num_arms):
            # Sample from Beta distribution for uncertainty
            ts_sample = self.arm_stats[i].sample(self.rng)

            # Blend network prediction with Thompson Sampling
            # More data → trust network more; less data → trust sampling more
            confidence = min(self.arm_stats[i].pulls / 20.0, 1.0)
            samples[i] = confidence * predicted_probs[i] + (1 - confidence) * ts_sample

        self.total_steps += 1
        return int(np.argmax(samples))

    def update(self, context: np.ndarray, arm: int, reward: float):
        """
        Update both the arm statistics and the neural network.

        Two updates happen:
        1. Beta distribution update (instant, per-arm)
        2. Neural network update (batched, every N steps)
        """
        # Update arm statistics
        self.arm_stats[arm].update(reward)

        # Store experience for network training
        self.experience_buffer.append((context, arm, reward))

        # Train network periodically
        if len(self.experience_buffer) >= self.update_frequency:
            self._train_network()

    def _train_network(self):
        """
        Train the neural network on collected experiences.

        The network learns to predict success probabilities given context.
        Loss: Binary Cross-Entropy (since reward is 0 or 1).
        """
        if len(self.experience_buffer) < 10:
            return

        # Sample a batch from experience buffer
        batch_size = min(64, len(self.experience_buffer))
        indices = self.rng.choice(len(self.experience_buffer), batch_size, replace=False)

        contexts = np.array([self.experience_buffer[i][0] for i in indices])
        arms = np.array([self.experience_buffer[i][1] for i in indices])
        rewards = np.array([self.experience_buffer[i][2] for i in indices])

        context_t = torch.FloatTensor(contexts).to(self.device)
        reward_t = torch.FloatTensor(rewards).to(self.device)

        # Forward pass
        pred_probs = self.network(context_t)

        # Select the predicted probability for the chosen arm
        arm_t = torch.LongTensor(arms).to(self.device)
        pred_for_arm = pred_probs.gather(1, arm_t.unsqueeze(1)).squeeze()

        # Binary cross-entropy loss
        loss = nn.functional.binary_cross_entropy(pred_for_arm, reward_t)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.training_stats.append({"loss": loss.item(), "step": self.total_steps})

    def get_arm_stats(self) -> list[dict]:
        """Get statistics for all arms."""
        return [
            {
                "arm": i,
                "mean": arm.mean,
                "uncertainty": arm.uncertainty,
                "pulls": arm.pulls,
            }
            for i, arm in enumerate(self.arm_stats)
        ]

    def save(self, path: str):
        """Save model state."""
        torch.save({
            "network_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "arm_stats": [(a.alpha, a.beta, a.pulls) for a in self.arm_stats],
            "total_steps": self.total_steps,
            "training_stats": self.training_stats,
        }, path)

    def load(self, path: str):
        """Load model state."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.network.load_state_dict(checkpoint["network_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.total_steps = checkpoint["total_steps"]
        self.training_stats = checkpoint.get("training_stats", [])
        for i, (a, b, p) in enumerate(checkpoint["arm_stats"]):
            self.arm_stats[i] = ArmStats(alpha=a, beta=b, pulls=p)