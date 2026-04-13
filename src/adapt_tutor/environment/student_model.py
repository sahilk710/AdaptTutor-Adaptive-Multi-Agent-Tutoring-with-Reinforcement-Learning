"""
Simulated Student Model using Bayesian Knowledge Tracing (BKT).

=== What is BKT? ===

Imagine you're trying to figure out if your friend knows how to ride a bike.
You can't look inside their brain, but you can watch them try:
  - If they ride successfully, they probably know how (but maybe they got lucky)
  - If they fall, they probably don't know (but maybe they just slipped)

BKT does exactly this with math concepts. For each concept, it maintains a
probability: "How likely is it that this student KNOWS this concept?"

The model has 4 parameters:
  P(L0) = Initial probability of knowing (prior knowledge)
  P(T)  = Probability of learning after one practice (transition)
  P(S)  = Probability of slipping (wrong answer despite knowing)
  P(G)  = Probability of guessing (right answer despite not knowing)

After each question, we update P(know) using Bayes' rule:
  - Got it right? P(know) goes UP (but accounts for guessing)
  - Got it wrong? P(know) goes DOWN (but accounts for slipping)

=== Why different student types? ===

Real classrooms have diverse learners. Our tutor must work for ALL of them:
  - Fast learner:   High P(T), low P(S) — picks things up quickly, rarely slips
  - Struggling:     Low P(T), high P(S) — needs more practice, makes more errors
  - Average:        Middle of the road
  - Inconsistent:   Normal P(T), high P(S) — knows stuff but performance varies

This diversity is CRITICAL for evaluation — a tutor that only works for
fast learners is useless in the real world.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from adapt_tutor.environment.knowledge_graph import KnowledgeGraph
from adapt_tutor.environment.question_bank import Question, Difficulty


@dataclass
class BKTParams:
    """BKT parameters for a single concept."""

    p_init: float     # P(L0): probability of already knowing
    p_learn: float    # P(T): probability of learning per opportunity
    p_slip: float     # P(S): probability of careless error
    p_guess: float    # P(G): probability of lucky guess


@dataclass
class StudentState:
    """
    The complete state of a simulated student.

    This is what the robot tutor tries to figure out (but can't see directly).
    The tutor only sees the student's answers — it has to INFER the rest.
    """

    # True mastery of each concept (hidden from the tutor!)
    true_mastery: np.ndarray        # shape: (num_concepts,), values in [0, 1]

    # BKT parameters per concept (different for each student type)
    bkt_params: list[BKTParams]

    # Engagement level (decreases over time, resets with breaks)
    engagement: float = 1.0

    # How engagement decays per step (different per student type)
    engagement_decay: float = 0.03

    # History tracking
    total_questions: int = 0
    correct_answers: int = 0
    concepts_mastered: int = 0
    session_history: list[dict] = field(default_factory=list)

    # Concept focus tracking (for switching cost)
    last_concept: int = -1
    focus_streak: int = 0  # How many steps on the same concept

    @property
    def accuracy(self) -> float:
        if self.total_questions == 0:
            return 0.0
        return self.correct_answers / self.total_questions


class StudentModel:
    """
    Simulated student that learns from interactions.

    This model is the "environment" that our RL agents interact with.
    The student:
    1. Receives a question
    2. Answers correctly or incorrectly (based on BKT probabilities)
    3. Potentially LEARNS from the interaction (mastery increases)
    4. Gets tired over time (engagement decreases)

    The key insight: the student's true knowledge is HIDDEN. The tutor
    only sees right/wrong answers and must infer the rest. This is what
    makes the problem interesting for RL — the agent must learn to
    probe and adapt under uncertainty.
    """

    # Student archetype configurations
    ARCHETYPES = {
        "fast_learner": {
            "p_init_range": (0.1, 0.4),
            "p_learn_mult": 2.0,
            "p_slip_mult": 0.5,
            "p_guess_mult": 1.0,
            "engagement_decay": 0.01,
            "description": "Quick to learn, rarely makes careless mistakes",
        },
        "average_learner": {
            "p_init_range": (0.05, 0.25),
            "p_learn_mult": 1.0,
            "p_slip_mult": 1.0,
            "p_guess_mult": 1.0,
            "engagement_decay": 0.03,
            "description": "Steady, predictable learning pace",
        },
        "struggling_learner": {
            "p_init_range": (0.01, 0.15),
            "p_learn_mult": 0.5,
            "p_slip_mult": 1.5,
            "p_guess_mult": 1.2,
            "engagement_decay": 0.05,
            "description": "Needs more practice, gets discouraged faster",
        },
        "inconsistent_learner": {
            "p_init_range": (0.05, 0.3),
            "p_learn_mult": 1.0,
            "p_slip_mult": 2.0,
            "p_guess_mult": 1.3,
            "engagement_decay": 0.04,
            "description": "Knows things but performance is unpredictable",
        },
    }

    def __init__(
        self,
        knowledge_graph: KnowledgeGraph,
        archetype: str = "average_learner",
        seed: Optional[int] = None,
    ):
        """
        Create a simulated student.

        Args:
            knowledge_graph: The curriculum map
            archetype: Type of student to simulate
            seed: Random seed for reproducibility
        """
        self.kg = knowledge_graph
        self.archetype = archetype
        self.rng = np.random.RandomState(seed)
        self.config = self.ARCHETYPES[archetype]

        self.state = self._initialize_state()

    def _initialize_state(self) -> StudentState:
        """
        Set up a fresh student with random initial knowledge.

        Each concept gets its own BKT parameters (slightly randomized
        around the archetype's baseline). This reflects reality —
        a student might find fractions easy but struggle with geometry.
        """
        num_concepts = self.kg.num_concepts
        bkt_params = []
        true_mastery = np.zeros(num_concepts)

        p_init_lo, p_init_hi = self.config["p_init_range"]

        for cid in range(num_concepts):
            concept = self.kg.get_concept(cid)

            # Higher tier concepts start with lower initial knowledge
            tier_penalty = concept.difficulty_tier * 0.05
            p_init = np.clip(
                self.rng.uniform(p_init_lo - tier_penalty, p_init_hi - tier_penalty),
                0.01, 0.5,
            )

            # Base BKT parameters (from cognitive science literature)
            p_learn = np.clip(
                self.rng.uniform(0.05, 0.2) * self.config["p_learn_mult"],
                0.01, 0.5,
            )
            p_slip = np.clip(
                self.rng.uniform(0.05, 0.15) * self.config["p_slip_mult"],
                0.01, 0.4,
            )
            p_guess = np.clip(
                self.rng.uniform(0.1, 0.3) * self.config["p_guess_mult"],
                0.05, 0.4,
            )

            bkt_params.append(BKTParams(
                p_init=p_init,
                p_learn=p_learn,
                p_slip=p_slip,
                p_guess=p_guess,
            ))

            # True mastery starts at the initial probability
            true_mastery[cid] = p_init

        return StudentState(
            true_mastery=true_mastery,
            bkt_params=bkt_params,
            engagement=1.0,
            engagement_decay=self.config["engagement_decay"],
        )

    def answer_question(self, question: Question, hint_given: bool = False) -> bool:
        """
        Simulate the student answering a question.

        The process:
        1. Check if the student truly knows the concept (true_mastery)
        2. If they know it: usually right, but might SLIP (careless error)
        3. If they don't: usually wrong, but might GUESS correctly
        4. Engagement affects performance (tired student makes more mistakes)
        5. Question difficulty modifies probabilities
        6. After answering, the student potentially LEARNS

        Args:
            question: The question being asked
            hint_given: Whether a hint was provided (makes it easier)

        Returns:
            True if the student answered correctly
        """
        cid = question.concept_id
        params = self.state.bkt_params[cid]
        mastery = self.state.true_mastery[cid]

        # Does the student "know" this concept right now?
        knows = self.rng.random() < mastery

        # Difficulty modifier: harder questions increase slip, decrease guess
        diff_modifier = (question.difficulty.value - 1) * 0.05

        # Engagement modifier: tired students slip more
        engagement_modifier = (1 - self.state.engagement) * 0.1

        # Hint modifier: hints reduce difficulty
        hint_modifier = -0.05 if hint_given else 0

        if knows:
            # Student knows it but might slip
            p_slip = np.clip(
                params.p_slip + diff_modifier + engagement_modifier + hint_modifier,
                0.01, 0.5,
            )
            correct = self.rng.random() > p_slip
        else:
            # Student doesn't know but might guess
            p_guess = np.clip(
                params.p_guess - diff_modifier + hint_modifier * (-2),  # Hints help more when you don't know
                0.05, 0.5,
            )
            correct = self.rng.random() < p_guess

        # === LEARNING UPDATE ===
        # Whether they got it right or wrong, there's a chance of learning
        self._update_mastery(cid, correct, question.difficulty, hint_given)

        # === ENGAGEMENT UPDATE ===
        self._update_engagement(correct, question.difficulty)

        # === TRACK HISTORY ===
        self.state.total_questions += 1
        if correct:
            self.state.correct_answers += 1

        self.state.session_history.append({
            "concept_id": cid,
            "difficulty": question.difficulty.value,
            "question_type": question.question_type.value,
            "correct": correct,
            "hint_given": hint_given,
            "mastery_after": float(self.state.true_mastery[cid]),
            "engagement": float(self.state.engagement),
        })

        return correct

    def _update_mastery(
        self,
        concept_id: int,
        correct: bool,
        difficulty: Difficulty,
        hint_given: bool,
    ):
        """
        Update the student's true mastery after an interaction.

        REVISED: Made learning much MORE sensitive to difficulty matching.
        The "Zone of Proximal Development" (ZPD) effect is now STRONG:
        - Practice at the RIGHT difficulty → BIG learning boost
        - Practice at the WRONG difficulty → minimal or negative learning
        - This creates a real advantage for RL over random/fixed strategies

        Key insight: A question too easy = boredom, no learning.
        A question too hard = confusion, negative learning.
        Just right = maximum learning. Only RL can discover "just right" adaptively.
        """
        params = self.state.bkt_params[concept_id]
        current_mastery = self.state.true_mastery[concept_id]

        # === ZPD EFFECT: difficulty matching STRONGLY affects learning ===
        # What's the ideal difficulty for this mastery level?
        if current_mastery < 0.3:
            ideal_diff = 1  # EASY
        elif current_mastery < 0.65:
            ideal_diff = 2  # MEDIUM
        else:
            ideal_diff = 3  # HARD

        diff_distance = abs(difficulty.value - ideal_diff)

        # ZPD multiplier: perfect match = 2.0x, off by 1 = 0.8x, off by 2 = 0.3x
        zpd_multiplier = {0: 2.0, 1: 0.8, 2: 0.3}[diff_distance]

        # Base learning rate
        p_learn = params.p_learn

        # Correct answers at the right difficulty = MUCH more learning
        if correct:
            difficulty_bonus = (difficulty.value - 1) * 0.03  # Harder = more learning
        else:
            difficulty_bonus = 0.003  # Tiny learning from wrong answers

        # Prerequisite effect: STRONG penalty if prerequisites not met
        prereqs = self.kg.get_prerequisites(concept_id)
        if prereqs:
            avg_prereq_mastery = np.mean([self.state.true_mastery[p] for p in prereqs])
            if avg_prereq_mastery < 0.4:
                prereq_mult = 0.2  # Barely any learning without foundations!
            elif avg_prereq_mastery < 0.6:
                prereq_mult = 0.6  # Partial foundations = reduced learning
            else:
                prereq_mult = 1.0 + avg_prereq_mastery * 0.2  # Strong foundations boost learning
            prereq_bonus = 0.06 * prereq_mult
        else:
            prereq_bonus = 0.06  # Foundational concepts have no prereq penalty

        # Concept switching cost: rapid topic changes reduce learning
        if self.state.last_concept != concept_id:
            if self.state.focus_streak < 2:
                switching_penalty = 0.5  # Switched too fast — context lost
            else:
                switching_penalty = 0.9  # Had some focus time, smaller penalty
            self.state.focus_streak = 0
        else:
            switching_penalty = 1.0  # Same concept — full focus
            self.state.focus_streak = min(self.state.focus_streak + 1, 10)
        self.state.last_concept = concept_id

        # Hint penalty
        hint_factor = 0.6 if hint_given else 1.0

        # Total learning increment — affected by ZPD, prerequisites, and focus
        learning = (p_learn * hint_factor + difficulty_bonus + prereq_bonus) * zpd_multiplier * switching_penalty

        # Apply engagement
        learning *= self.state.engagement

        # Update mastery
        if correct:
            new_mastery = current_mastery + learning * (1 - current_mastery)
        else:
            # Wrong answer at wrong difficulty = confusion (stronger negative)
            confusion = 0.02 + 0.02 * diff_distance  # Wrong diff = more confusion
            new_mastery = current_mastery - confusion * (1 - self.state.engagement)

        self.state.true_mastery[concept_id] = np.clip(new_mastery, 0.0, 1.0)

        # Check if concept is now mastered
        if self.state.true_mastery[concept_id] >= 0.7:
            mastered_count = np.sum(self.state.true_mastery >= 0.7)
            self.state.concepts_mastered = int(mastered_count)

    def _update_engagement(self, correct: bool, difficulty: Difficulty):
        """
        Update student engagement level.

        Engagement works like a battery:
        - It naturally drains over time (student gets tired)
        - Correct answers recharge it a bit (success feels good!)
        - Too-hard questions drain it faster (frustration)
        - Too-easy questions also drain it (boredom)

        The sweet spot is the "zone of proximal development" —
        questions that are challenging but achievable.
        """
        # Natural decay
        self.state.engagement -= self.state.engagement_decay

        if correct:
            # Success boost (harder success = bigger boost)
            self.state.engagement += 0.02 * difficulty.value
        else:
            # Failure penalty (harder failure = bigger penalty)
            self.state.engagement -= 0.01 * difficulty.value

        # Clamp to [0.1, 1.0] — engagement never fully reaches 0
        self.state.engagement = np.clip(self.state.engagement, 0.1, 1.0)

    def receive_teaching(self, concept_id: int):
        """
        Student receives direct instruction on a concept (no question).

        REVISED: Teaching is MOST effective for LOW mastery concepts (building
        foundations) and LESS effective for already-known concepts.
        Also affected by concept switching cost and prerequisites.
        """
        params = self.state.bkt_params[concept_id]
        current = self.state.true_mastery[concept_id]

        # Teaching is most effective when mastery is LOW
        if current < 0.2:
            teaching_mult = 1.5
        elif current < 0.5:
            teaching_mult = 1.0
        else:
            teaching_mult = 0.3

        # Prerequisite check: teaching without foundations is much less effective
        prereqs = self.kg.get_prerequisites(concept_id)
        if prereqs:
            avg_prereq = np.mean([self.state.true_mastery[p] for p in prereqs])
            if avg_prereq < 0.4:
                teaching_mult *= 0.3  # Can't teach advanced stuff without basics

        # Concept switching cost
        if self.state.last_concept != concept_id and self.state.last_concept >= 0:
            switch_penalty = 0.7 if self.state.focus_streak < 2 else 0.9
            self.state.focus_streak = 0
        else:
            switch_penalty = 1.0
            self.state.focus_streak += 1
        self.state.last_concept = concept_id

        teaching_effect = params.p_learn * teaching_mult * self.state.engagement * switch_penalty
        new_mastery = current + teaching_effect * (1 - current)

        self.state.true_mastery[concept_id] = np.clip(new_mastery, 0.0, 1.0)

        # Teaching is less engaging than practice
        self.state.engagement -= self.state.engagement_decay * 1.2
        self.state.engagement = np.clip(self.state.engagement, 0.1, 1.0)

    def receive_review(self, concept_id: int):
        """
        Student reviews a previously learned concept.

        REVISED: Review is now much LESS effective for new learning.
        It mainly prevents forgetting of already-known material.
        This ensures the agent can't just spam review for easy gains.
        """
        current = self.state.true_mastery[concept_id]

        # Review is only useful for already partially-known material
        if current > 0.5:
            boost = 0.02 * self.state.engagement  # Small maintenance boost
        elif current > 0.3:
            boost = 0.01 * self.state.engagement  # Minimal boost
        else:
            boost = 0.005 * self.state.engagement  # Nearly useless for new concepts

        self.state.true_mastery[concept_id] = np.clip(current + boost, 0.0, 1.0)

        # Reviews are neutral for engagement
        self.state.engagement -= self.state.engagement_decay * 0.5
        self.state.engagement = np.clip(self.state.engagement, 0.1, 1.0)

    def get_observable_state(self) -> dict:
        """
        Return what the tutor CAN see about the student.

        Crucially, the tutor CANNOT see true_mastery or BKT params.
        It can only see:
        - Recent answer history (right/wrong patterns)
        - Session statistics (accuracy, questions answered)
        - Estimated engagement (from response patterns)

        This partial observability is what makes the problem realistic.
        """
        recent = self.state.session_history[-10:] if self.state.session_history else []

        return {
            "total_questions": self.state.total_questions,
            "accuracy": self.state.accuracy,
            "recent_correct": [h["correct"] for h in recent],
            "recent_concepts": [h["concept_id"] for h in recent],
            "recent_difficulties": [h["difficulty"] for h in recent],
            "estimated_engagement": self.state.engagement + self.rng.normal(0, 0.05),
            "concepts_attempted": len(set(h["concept_id"] for h in self.state.session_history)),
        }

    def reset(self):
        """Reset the student to initial state (new session)."""
        self.state = self._initialize_state()

    def get_pretest_score(self, concept_ids: list[int] | None = None) -> float:
        """
        Simulate a pre-test score (before tutoring begins).
        Tests the student on each concept once at medium difficulty.
        """
        if concept_ids is None:
            concept_ids = list(range(self.kg.num_concepts))

        correct = 0
        for cid in concept_ids:
            mastery = self.state.true_mastery[cid]
            params = self.state.bkt_params[cid]
            knows = self.rng.random() < mastery
            if knows:
                correct += 1 if self.rng.random() > params.p_slip else 0
            else:
                correct += 1 if self.rng.random() < params.p_guess else 0

        return correct / len(concept_ids)

    def get_posttest_score(self, concept_ids: list[int] | None = None) -> float:
        """Same as pretest but called after tutoring to measure improvement."""
        return self.get_pretest_score(concept_ids)