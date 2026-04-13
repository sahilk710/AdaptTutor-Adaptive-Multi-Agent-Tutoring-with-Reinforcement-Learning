"""
Knowledge Tracker Agent: The "Memory" that tracks what the student knows.

=== What does the Knowledge Tracker do? ===

Imagine you're a teacher with 30 students. You can't possibly remember
exactly what each student knows about every topic. But you can make
ESTIMATES based on their test scores and classwork.

The Knowledge Tracker does this systematically:
  - It watches the student answer questions
  - It updates its BELIEF about what the student knows
  - It provides this estimate to the other agents

=== How does it work? ===

It uses a simplified version of Bayesian Knowledge Tracing (BKT):

When a student answers correctly:
  P(know | correct) = P(correct | know) × P(know) / P(correct)

In plain English: "If they got it right, it's probably because they know it,
but they might have just guessed."

When a student answers incorrectly:
  P(know | wrong) = P(wrong | know) × P(know) / P(wrong)

In plain English: "If they got it wrong, they probably don't know it,
but they might have just made a careless mistake."

=== Why is this a separate agent? ===

1. Separation of concerns: The Coordinator doesn't need to worry about HOW
   mastery is estimated — it just uses the estimates
2. The tracker can use sophisticated methods without complicating other agents
3. It's a realistic architecture — real tutoring systems have separate
   knowledge tracing modules
"""

from __future__ import annotations

import numpy as np
from typing import Any, Optional

from adapt_tutor.agents.base_agent import BaseAgent
from adapt_tutor.environment.knowledge_graph import KnowledgeGraph
from adapt_tutor.environment.question_bank import Difficulty


class KnowledgeTrackerAgent(BaseAgent):
    """
    Tracks estimated mastery of each concept using Bayesian updates.

    This agent doesn't make decisions — it provides INFORMATION to other agents.
    Think of it as the "intelligence department" of our tutoring team.
    """

    def __init__(
        self,
        knowledge_graph: Optional[KnowledgeGraph] = None,
        initial_mastery: float = 0.3,
        p_slip: float = 0.1,
        p_guess: float = 0.2,
    ):
        super().__init__(name="KnowledgeTracker")

        self.kg = knowledge_graph or KnowledgeGraph()
        self.initial_mastery = initial_mastery
        self.p_slip = p_slip    # P(wrong | know) — careless mistake probability
        self.p_guess = p_guess  # P(right | don't know) — lucky guess probability

        # Estimated mastery for each concept
        self.mastery = np.full(self.kg.num_concepts, initial_mastery, dtype=np.float32)

        # Confidence in our estimates (increases with more observations)
        self.confidence = np.zeros(self.kg.num_concepts, dtype=np.float32)

        # How many questions we've seen per concept
        self.observations_per_concept = np.zeros(self.kg.num_concepts, dtype=np.int32)

        # History for analysis
        self.mastery_history: list[np.ndarray] = [self.mastery.copy()]

    def observe(self, state: dict[str, Any]) -> None:
        """Process state (no-op for tracker, it updates on results)."""
        pass

    def act(self, state: dict[str, Any]) -> np.ndarray:
        """
        Return the current mastery estimates.

        This is the "action" of the knowledge tracker: providing information.
        Other agents use this to make their decisions.

        Returns:
            mastery: Array of shape (num_concepts,) with values in [0, 1]
        """
        return self.mastery.copy()

    def update(self, state: dict[str, Any], action: Any, result: dict[str, Any]) -> None:
        """
        Update mastery estimates based on the student's response.

        Uses Bayes' rule to update our belief about the student's knowledge.

        If the student answered a question about concept C:
          - Correct: P(know C) goes UP (but accounts for lucky guessing)
          - Wrong: P(know C) goes DOWN (but accounts for careless slipping)

        The update is stronger for:
          - Harder questions (more informative)
          - Assessments (no hints, more reliable signal)
        """
        concept_id = result.get("concept_id", state.get("concept_id"))
        correct = result.get("correct")
        action_type = result.get("type", "")

        if correct is None or concept_id is None:
            return  # No question was asked

        # Adjust slip/guess based on difficulty
        difficulty = result.get("difficulty", "MEDIUM")
        if isinstance(difficulty, str):
            diff_val = {"EASY": 1, "MEDIUM": 2, "HARD": 3}.get(difficulty, 2)
        else:
            diff_val = difficulty

        # Harder questions: more slipping, less guessing
        adjusted_slip = self.p_slip + (diff_val - 2) * 0.03
        adjusted_guess = self.p_guess - (diff_val - 2) * 0.03
        adjusted_slip = np.clip(adjusted_slip, 0.01, 0.4)
        adjusted_guess = np.clip(adjusted_guess, 0.05, 0.4)

        # === BAYESIAN UPDATE ===
        prior = self.mastery[concept_id]

        if correct:
            # P(know | correct) using Bayes' rule
            p_correct_given_know = 1 - adjusted_slip
            p_correct_given_not_know = adjusted_guess
            p_correct = p_correct_given_know * prior + p_correct_given_not_know * (1 - prior)

            if p_correct > 0:
                posterior = p_correct_given_know * prior / p_correct
            else:
                posterior = prior
        else:
            # P(know | wrong) using Bayes' rule
            p_wrong_given_know = adjusted_slip
            p_wrong_given_not_know = 1 - adjusted_guess
            p_wrong = p_wrong_given_know * prior + p_wrong_given_not_know * (1 - prior)

            if p_wrong > 0:
                posterior = p_wrong_given_know * prior / p_wrong
            else:
                posterior = prior

        # Assessment gives more weight (more reliable signal)
        if action_type == "assessment":
            # Move more aggressively toward the posterior
            self.mastery[concept_id] = posterior
        else:
            # Smooth update (blend old and new estimate)
            alpha = 0.7  # How much to trust the new observation
            self.mastery[concept_id] = alpha * posterior + (1 - alpha) * prior

        self.mastery[concept_id] = np.clip(self.mastery[concept_id], 0.01, 0.99)

        # Update confidence and observation count
        self.observations_per_concept[concept_id] += 1
        self.confidence[concept_id] = min(
            self.observations_per_concept[concept_id] / 10.0, 1.0
        )

        # === PROPAGATE TO RELATED CONCEPTS ===
        self._propagate_estimates(concept_id)

        # Track history
        self.mastery_history.append(self.mastery.copy())
        self.step_count += 1

    def _propagate_estimates(self, concept_id: int):
        """
        Propagate mastery information to related concepts.

        If a student masters all prerequisites of concept X, our estimate
        of X should increase slightly (they're better prepared).

        If a student fails a concept, our estimate of concepts that
        depend on it should decrease slightly (shaky foundation).

        This is a simple form of constraint propagation.
        """
        # If this concept was just estimated high, boost dependents slightly
        if self.mastery[concept_id] > 0.7:
            for dependent in self.kg.get_unlocked_by(concept_id):
                if self.confidence[dependent] < 0.5:  # Only if we're uncertain
                    self.mastery[dependent] = min(
                        self.mastery[dependent] + 0.02, 0.99
                    )

        # If this concept was just estimated low, reduce dependent estimates
        elif self.mastery[concept_id] < 0.3:
            for dependent in self.kg.get_unlocked_by(concept_id):
                if self.confidence[dependent] < 0.5:
                    self.mastery[dependent] = max(
                        self.mastery[dependent] - 0.02, 0.01
                    )

    def get_ready_concepts(self, threshold: float = 0.7) -> list[int]:
        """Which concepts is the student ready to learn?"""
        return self.kg.get_ready_concepts(self.mastery, threshold)

    def get_weakest_concepts(self, n: int = 3) -> list[int]:
        """Which concepts does the student struggle with most?"""
        return list(np.argsort(self.mastery)[:n])

    def get_strongest_concepts(self, n: int = 3) -> list[int]:
        """Which concepts has the student mastered?"""
        return list(np.argsort(self.mastery)[-n:][::-1])

    def get_estimation_error(self, true_mastery: np.ndarray) -> float:
        """
        Compare our estimates to the true mastery (for evaluation only!).

        In a real system, we'd never have access to true mastery.
        We use this during experiments to measure how good our tracker is.
        """
        return float(np.mean(np.abs(self.mastery - true_mastery)))

    def reset(self) -> None:
        super().reset()
        self.mastery = np.full(self.kg.num_concepts, self.initial_mastery, dtype=np.float32)
        self.confidence = np.zeros(self.kg.num_concepts, dtype=np.float32)
        self.observations_per_concept = np.zeros(self.kg.num_concepts, dtype=np.int32)
        self.mastery_history = [self.mastery.copy()]