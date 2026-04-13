"""
Question Selector Agent: The "Librarian" who picks the perfect question.

=== What does the Question Selector do? ===

Given that the Coordinator decided to practice (or assess), the Question
Selector picks the SPECIFIC question to ask. It decides:
  - Difficulty: Easy, Medium, or Hard?
  - Type: Conceptual, Procedural, or Applied?

This gives us 3 × 3 = 9 possible choices (the "arms" of our bandit).

=== Why does this matter? ===

Asking the RIGHT question is crucial for learning:
  - Too easy → student is bored, no learning happens
  - Too hard → student is frustrated, gives up
  - Just right → student is challenged but can succeed → maximum learning!

This "just right" zone is called the "Zone of Proximal Development" (ZPD),
a concept from educational psychology (Vygotsky, 1978). Our agent learns
to find each student's ZPD automatically.

=== How does it learn? ===

It uses Contextual Thompson Sampling:
  1. Look at who the student is (context: their mastery, engagement, etc.)
  2. For each of the 9 question types, estimate: "Will the student
     succeed AND learn from this?"
  3. Add some randomness (exploration!) and pick the best option
  4. After the student answers, update estimates

Over time, it learns patterns like:
  - "Low-mastery students learn best from easy conceptual questions"
  - "High-mastery students need hard applied questions to keep learning"
  - "Frustrated students benefit from easy procedural questions (quick wins)"
"""

from __future__ import annotations

import numpy as np
from typing import Any, Optional

from adapt_tutor.agents.base_agent import BaseAgent
from adapt_tutor.rl.contextual_bandit import ContextualThompsonSampling
from adapt_tutor.environment.question_bank import (
    QuestionBank,
    Question,
    Difficulty,
    QuestionType,
)


class QuestionSelectorAgent(BaseAgent):
    """
    Uses Contextual Thompson Sampling to select optimal questions.

    Arms (9 total):
      0: Easy + Conceptual      3: Easy + Procedural      6: Easy + Applied
      1: Medium + Conceptual    4: Medium + Procedural     7: Medium + Applied
      2: Hard + Conceptual      5: Hard + Procedural       8: Hard + Applied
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
        super().__init__(name="QuestionSelector")

        self.bandit = ContextualThompsonSampling(
            context_size=context_size,
            num_arms=num_arms,
            hidden_size=hidden_size,
            learning_rate=learning_rate,
            seed=seed,
            device=device,
        )

        self.question_bank = QuestionBank(seed=seed)
        self.last_context: Optional[np.ndarray] = None
        self.last_arm: Optional[int] = None

        # Track question selection patterns for analysis
        self.selection_history: list[dict] = []

    def observe(self, state: dict[str, Any]) -> None:
        """Build context vector from the current state."""
        self.last_context = self.bandit.get_context(
            estimated_mastery=state["estimated_mastery"],
            concept_id=state["concept_id"],
            engagement=state["engagement"],
            recent_accuracy=state.get("recent_accuracy", 0.5),
        )

    def act(self, state: dict[str, Any]) -> Question:
        """
        Select and generate a question using Thompson Sampling.

        Steps:
        1. Build context from student state
        2. Thompson Sampling picks the best arm (difficulty × type)
        3. Generate a question with those parameters

        Returns:
            A Question object ready to present to the student
        """
        # Build context if not already done
        if self.last_context is None:
            self.observe(state)

        # Select arm using Thompson Sampling
        arm = self.bandit.select_arm(self.last_context)
        self.last_arm = arm

        # Convert arm index to difficulty and type
        difficulty, q_type = self.question_bank.arm_to_config(arm)

        # Generate the question
        concept_id = state["concept_id"]
        question = self.question_bank.generate_question(concept_id, difficulty, q_type)

        # Log the selection
        self.selection_history.append({
            "concept_id": concept_id,
            "arm": arm,
            "difficulty": difficulty.name,
            "question_type": q_type.name,
            "context": self.last_context.tolist() if self.last_context is not None else None,
        })

        self.step_count += 1
        return question

    def update(self, state: dict[str, Any], action: Any, result: dict[str, Any]) -> None:
        """
        Update the bandit based on the student's response.

        Reward design for question selection:
          - Student got it right at appropriate difficulty → high reward
          - Student got it right but it was too easy → medium reward
          - Student got it wrong but it was appropriately hard → small reward
          - Student got it wrong and it was way too hard → low reward

        The key insight: we don't just reward correct answers.
        We reward questions at the RIGHT DIFFICULTY LEVEL.
        Questions in the "zone of proximal development" get the highest rewards.
        """
        if self.last_context is None or self.last_arm is None:
            return

        correct = result.get("correct", False)
        mastery = state.get("estimated_mastery", np.zeros(15))
        concept_id = state.get("concept_id", 0)
        concept_mastery = mastery[concept_id] if concept_id < len(mastery) else 0.5

        # Get the difficulty of the question we asked
        difficulty, _ = self.question_bank.arm_to_config(self.last_arm)

        # Calculate reward based on Zone of Proximal Development
        reward = self._compute_zpd_reward(correct, difficulty, concept_mastery)

        # Update the bandit
        self.bandit.update(self.last_context, self.last_arm, reward)

        # Reset for next question
        self.last_context = None
        self.last_arm = None

    def _compute_zpd_reward(
        self,
        correct: bool,
        difficulty: Difficulty,
        mastery: float,
    ) -> float:
        """
        Compute reward based on Zone of Proximal Development.

        The ZPD is the sweet spot where:
        - The question is hard enough to be challenging
        - But not so hard that the student can't do it

        Optimal difficulty depends on mastery:
        - Low mastery (0-0.3) → Easy questions are best
        - Medium mastery (0.3-0.7) → Medium questions are best
        - High mastery (0.7-1.0) → Hard questions are best

        We reward questions that match this pattern.
        """
        # What's the "right" difficulty for this mastery level?
        if mastery < 0.3:
            ideal_diff = Difficulty.EASY
        elif mastery < 0.7:
            ideal_diff = Difficulty.MEDIUM
        else:
            ideal_diff = Difficulty.HARD

        # Base reward from correctness
        if correct:
            base_reward = 0.7
        else:
            base_reward = 0.2  # Some reward even for wrong (they tried!)

        # Bonus for matching the ZPD
        diff_distance = abs(difficulty.value - ideal_diff.value)
        if diff_distance == 0:
            zpd_bonus = 0.3  # Perfect match!
        elif diff_distance == 1:
            zpd_bonus = 0.1  # Close
        else:
            zpd_bonus = -0.1  # Way off

        return np.clip(base_reward + zpd_bonus, 0.0, 1.0)

    def get_selection_stats(self) -> dict:
        """Get statistics about question selection patterns."""
        if not self.selection_history:
            return {}

        difficulties = [s["difficulty"] for s in self.selection_history]
        types = [s["question_type"] for s in self.selection_history]

        return {
            "total_selections": len(self.selection_history),
            "difficulty_distribution": {
                d: difficulties.count(d) / len(difficulties)
                for d in ["EASY", "MEDIUM", "HARD"]
            },
            "type_distribution": {
                t: types.count(t) / len(types)
                for t in ["CONCEPTUAL", "PROCEDURAL", "APPLIED"]
            },
            "arm_stats": self.bandit.get_arm_stats(),
        }

    def reset(self) -> None:
        super().reset()
        self.last_context = None
        self.last_arm = None

    def save(self, path: str):
        self.bandit.save(path)

    def load(self, path: str):
        self.bandit.load(path)