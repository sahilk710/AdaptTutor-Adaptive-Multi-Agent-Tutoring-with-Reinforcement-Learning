"""
Baseline Strategies: Dumb tutors to compare our RL tutor against.

=== Why do we need baselines? ===

If your robot tutor achieves a learning gain of 0.15, is that good?
You can't answer that without comparing to something. That's what baselines do.

We implement 3 baselines:

1. RANDOM: Picks a random action every turn.
   → This is the absolute floor. If our RL tutor can't beat random, something is wrong.

2. FIXED CURRICULUM: Follows a pre-set sequence (teach → easy → medium → hard → assess).
   → This is what a textbook does. It ignores the student completely.

3. RULE-BASED ADAPTIVE: Uses hand-written if/else rules to adapt.
   → This is what a simple tutoring system would do. It adapts, but not optimally.

Our RL tutor should beat ALL THREE to prove that RL adds value.
The gap between RL and rule-based is the most important comparison —
it shows that LEARNING from experience is better than hand-written rules.

=== Evaluation methodology ===

All strategies are tested on the SAME simulated students with the SAME
random seeds, ensuring a fair comparison. We run multiple episodes and
report mean ± standard deviation with statistical significance tests.
"""

from __future__ import annotations

import numpy as np
from typing import Optional

from adapt_tutor.environment.tutoring_env import TutoringEnv, TutorAction
from adapt_tutor.environment.knowledge_graph import KnowledgeGraph


class RandomBaseline:
    """
    Picks a completely random action each turn.

    Expected behavior: Terrible. Random actions don't consider the student
    at all. But it establishes the minimum possible performance.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.RandomState(seed)
        self.name = "Random"

    def select_action(self, obs: np.ndarray) -> int:
        return self.rng.randint(0, len(TutorAction))


class FixedCurriculumBaseline:
    """
    Follows a fixed teaching sequence regardless of student performance.

    Cycle: TEACH → PRACTICE_EASY → PRACTICE_MEDIUM → PRACTICE_HARD → ASSESS → (repeat)

    Expected behavior: OK for average students, bad for others.
    Fast learners get bored (too slow). Struggling learners get overwhelmed
    (moves to harder questions too quickly). This is the "one size fits all" approach.
    """

    def __init__(self):
        self.name = "Fixed Curriculum"
        self.step = 0
        # Repeating cycle of actions
        self.sequence = [
            TutorAction.TEACH,
            TutorAction.PRACTICE_EASY,
            TutorAction.PRACTICE_EASY,
            TutorAction.PRACTICE_MEDIUM,
            TutorAction.PRACTICE_MEDIUM,
            TutorAction.PRACTICE_HARD,
            TutorAction.ASSESS,
            TutorAction.REVIEW,
        ]

    def select_action(self, obs: np.ndarray) -> int:
        action = self.sequence[self.step % len(self.sequence)]
        self.step += 1
        return action.value

    def reset(self):
        self.step = 0


class RuleBasedAdaptiveBaseline:
    """
    Uses hand-written rules to adapt to the student.

    Rules:
    1. If concept mastery < 0.2: TEACH (student needs instruction)
    2. If concept mastery < 0.4: PRACTICE_EASY (student needs easy practice)
    3. If concept mastery < 0.6: PRACTICE_MEDIUM (student can handle medium)
    4. If concept mastery < 0.8: PRACTICE_HARD (push toward mastery)
    5. If concept mastery >= 0.8: ASSESS (check if truly mastered)
    6. If engagement < 0.3: REVIEW (easy content to rebuild confidence)
    7. If recent accuracy < 0.3: EXPLAIN (student needs help)

    Expected behavior: Decent. These are reasonable rules, but they
    can't capture subtle patterns that RL discovers through experience.
    For example, RL might learn that switching between concepts maintains
    engagement, or that a specific sequence of actions works better
    for struggling students.
    """

    def __init__(self, num_concepts: int = 15):
        self.name = "Rule-Based Adaptive"
        self.num_concepts = num_concepts

    def select_action(self, obs: np.ndarray) -> int:
        """Select action based on hand-written rules."""
        # Parse observation vector
        # obs[0:15] = mastery estimates, obs[15:20] = recent accuracy
        # obs[20] = engagement, obs[21] = progress, obs[22] = current concept, obs[23] = mastered fraction
        current_concept_idx = int(obs[22] * (self.num_concepts - 1))
        concept_mastery = obs[min(current_concept_idx, self.num_concepts - 1)]
        recent_accuracy = np.mean(obs[15:20])
        engagement = obs[20]

        # Rule 6: Low engagement → review (highest priority)
        if engagement < 0.3:
            return TutorAction.REVIEW.value

        # Rule 7: Very low recent accuracy → explain
        if recent_accuracy < 0.3:
            return TutorAction.EXPLAIN.value

        # Rules 1-5: Mastery-based progression
        if concept_mastery < 0.2:
            return TutorAction.TEACH.value
        elif concept_mastery < 0.4:
            return TutorAction.PRACTICE_EASY.value
        elif concept_mastery < 0.6:
            return TutorAction.PRACTICE_MEDIUM.value
        elif concept_mastery < 0.8:
            return TutorAction.PRACTICE_HARD.value
        else:
            return TutorAction.ASSESS.value


def run_baseline(
    baseline,
    num_episodes: int = 100,
    student_types: list[str] | None = None,
    seed: int = 42,
) -> dict:
    """
    Run a baseline strategy and collect metrics.

    Returns the same metrics format as SessionManager.evaluate()
    for easy comparison.
    """
    if student_types is None:
        student_types = ["average_learner", "fast_learner", "struggling_learner", "inconsistent_learner"]

    kg = KnowledgeGraph()
    env = TutoringEnv(knowledge_graph=kg, max_steps=50, seed=seed)

    results = {
        "name": baseline.name,
        "learning_gains": [],
        "rewards": [],
        "engagements": [],
        "concepts_mastered": [],
        "per_type": {st: [] for st in student_types},
    }

    for i in range(num_episodes):
        archetype = student_types[i % len(student_types)]

        if hasattr(baseline, "reset"):
            baseline.reset()

        obs, info = env.reset(options={"archetype": archetype})
        total_reward = 0
        engagements = []
        done = False

        while not done:
            action = baseline.select_action(obs)
            obs, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            engagements.append(float(env.student.state.engagement))

        # Use true mastery directly (consistent with RL evaluation)
        posttest = float(env.student.state.true_mastery.mean())
        learning_gain = posttest - info.get("pretest_score", 0)

        results["learning_gains"].append(learning_gain)
        results["rewards"].append(total_reward)
        results["engagements"].append(float(np.mean(engagements)))
        results["concepts_mastered"].append(env.student.state.concepts_mastered)
        results["per_type"][archetype].append(learning_gain)

    return {
        "name": baseline.name,
        "mean_learning_gain": float(np.mean(results["learning_gains"])),
        "std_learning_gain": float(np.std(results["learning_gains"])),
        "mean_reward": float(np.mean(results["rewards"])),
        "mean_engagement": float(np.mean(results["engagements"])),
        "mean_concepts_mastered": float(np.mean(results["concepts_mastered"])),
        "per_type_learning_gain": {
            st: float(np.mean(gains)) if gains else 0.0
            for st, gains in results["per_type"].items()
        },
        "raw": results,
    }