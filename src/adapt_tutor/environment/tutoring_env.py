"""
Tutoring Environment: The "game" that our RL agents play.

=== How RL Works (simple version) ===

Reinforcement Learning is like training a dog:
  1. Dog sees a situation (STATE) — e.g., owner holding a ball
  2. Dog does something (ACTION) — e.g., sits, barks, or fetches
  3. Dog gets a treat or not (REWARD) — e.g., treat for fetching!
  4. Dog learns: "when owner holds ball, I should fetch"

Our tutoring environment works the same way:
  1. Tutor sees student state — recent answers, engagement, progress
  2. Tutor picks an action — teach, practice, review, etc.
  3. Tutor gets a reward — did the student learn? Are they engaged?
  4. Tutor learns: "for a struggling student, I should review first"

=== The Gymnasium Interface ===

Gymnasium (formerly OpenAI Gym) provides a standard interface:
  - env.reset() → initial state
  - env.step(action) → next_state, reward, done, truncated, info
  - env.observation_space → what states look like
  - env.action_space → what actions are available

This standard interface means our environment works with ANY RL library.

=== Actions (What the tutor can do) ===

  0: TEACH        — Explain a new concept to the student
  1: PRACTICE_EASY — Give an easy practice question
  2: PRACTICE_MED  — Give a medium practice question
  3: PRACTICE_HARD — Give a hard practice question
  4: REVIEW        — Review a previously learned concept
  5: ASSESS        — Test the student (no hints, formal assessment)
  6: EXPLAIN       — Give a detailed explanation with examples

=== State (What the tutor can see) ===

The tutor sees a vector with:
  - Estimated mastery per concept (from Knowledge Tracker)
  - Recent accuracy (last 5 questions)
  - Engagement estimate
  - Session progress (how far into the session we are)
  - Current concept focus
  - Number of concepts mastered so far
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from adapt_tutor.environment.knowledge_graph import KnowledgeGraph
from adapt_tutor.environment.question_bank import QuestionBank, Difficulty, QuestionType
from adapt_tutor.environment.student_model import StudentModel


class TutorAction(IntEnum):
    """
    The 7 things our robot tutor can do each turn.

    Think of these like tools in a teacher's toolbox:
    - TEACH: "Let me explain this to you" (lecture)
    - PRACTICE_EASY/MED/HARD: "Try this problem" (at different levels)
    - REVIEW: "Let's go over what we learned before" (reinforcement)
    - ASSESS: "Pop quiz!" (testing without help)
    - EXPLAIN: "Here's a detailed walkthrough" (deep explanation)
    """
    TEACH = 0
    PRACTICE_EASY = 1
    PRACTICE_MEDIUM = 2
    PRACTICE_HARD = 3
    REVIEW = 4
    ASSESS = 5
    EXPLAIN = 6


class TutoringEnv(gym.Env):
    """
    Gymnasium environment for adaptive tutoring.

    This is the main "arena" where our RL agents learn to tutor.
    Each episode is one tutoring session with one simulated student.
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        knowledge_graph: Optional[KnowledgeGraph] = None,
        student_archetype: str = "average_learner",
        max_steps: int = 50,
        seed: Optional[int] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        self.kg = knowledge_graph or KnowledgeGraph()
        self.student_archetype = student_archetype
        self.max_steps = max_steps
        self.render_mode = render_mode
        self._seed = seed

        self.question_bank = QuestionBank(seed=seed)

        # === ACTION SPACE ===
        # 7 possible actions (teach, practice_easy/med/hard, review, assess, explain)
        self.action_space = spaces.Discrete(len(TutorAction))

        # === OBSERVATION SPACE ===
        # What the tutor can see about the student
        # Shape: [estimated_mastery(15) + recent_accuracy(5) + engagement(1)
        #         + session_progress(1) + current_concept(1) + concepts_mastered(1)]
        # Total: 15 + 5 + 1 + 1 + 1 + 1 = 24 features
        num_concepts = self.kg.num_concepts
        self.obs_size = num_concepts + 5 + 4  # 15 + 5 + 4 = 24

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.obs_size,),
            dtype=np.float32,
        )

        # Internal state
        self.student: Optional[StudentModel] = None
        self.estimated_mastery: Optional[np.ndarray] = None
        self.current_concept: int = 0
        self.step_count: int = 0
        self.recent_correct: list[float] = []
        self.pretest_score: float = 0.0
        self.episode_reward: float = 0.0
        self._episode_count: int = 0  # Track episode number for seed diversity

        # Action tracking (to penalize repetition)
        self.action_history: list[int] = []
        self.concept_visit_counts: dict[int, int] = {}

        # Tracking for analysis
        self.episode_history: list[dict] = []

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        """
        Start a new tutoring session.

        This is called at the beginning of each episode. It:
        1. Creates a new simulated student
        2. Runs a pre-test to establish baseline
        3. Initializes the tutor's estimate of student knowledge
        4. Returns the initial observation

        The pre-test is important: it measures where the student starts
        so we can calculate learning gain at the end.
        """
        super().reset(seed=seed)

        # Allow dynamic archetype selection
        archetype = self.student_archetype
        if options and "archetype" in options:
            archetype = options["archetype"]

        # Create fresh student — use a DIFFERENT seed each episode for diversity
        # FIX: Previously all episodes used the same seed = same student = no learning
        self._episode_count += 1
        if seed is not None:
            ep_seed = seed
        elif self._seed is not None:
            ep_seed = self._seed + self._episode_count  # Different student each time!
        else:
            ep_seed = self._episode_count
        self.student = StudentModel(self.kg, archetype=archetype, seed=ep_seed)

        # Run pre-test using TRUE MASTERY directly (less noisy than simulated test)
        # FIX: The old method simulated 15 test questions, adding huge variance
        self.pretest_score = float(self.student.state.true_mastery.mean())

        # Initialize tutor's estimate (starts uncertain — all at 0.3)
        self.estimated_mastery = np.full(self.kg.num_concepts, 0.3, dtype=np.float32)

        # Start with the first concept in topological order
        topo = self.kg.topological_order()
        self.current_concept = topo[0]

        # Reset tracking
        self.step_count = 0
        self.recent_correct = []
        self.episode_history = []
        self.episode_reward = 0.0
        self.action_history = []
        self.concept_visit_counts = {}

        obs = self._get_observation()
        info = {
            "pretest_score": self.pretest_score,
            "student_archetype": archetype,
        }

        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute one tutoring action and observe the result.

        This is the core game loop:
        1. Tutor picks an action
        2. We execute it on the student
        3. We calculate the reward
        4. We update our estimates
        5. We return the new state

        Returns:
            observation: What the tutor sees now
            reward: How good was that action?
            terminated: Is the session over (student mastered everything)?
            truncated: Did we run out of time?
            info: Extra information for logging
        """
        action = TutorAction(action)
        self.step_count += 1

        # === EXECUTE THE ACTION ===
        result = self._execute_action(action)

        # === CHOOSE NEXT CONCEPT TO FOCUS ON ===
        self._update_concept_focus()

        # === CALCULATE REWARD ===
        reward = self._calculate_reward(action, result)
        self.episode_reward += reward

        # === CHECK IF DONE ===
        terminated = self._check_mastery()  # Student mastered everything!
        truncated = self.step_count >= self.max_steps  # Ran out of time

        # === BUILD OBSERVATION ===
        obs = self._get_observation()

        # === INFO FOR LOGGING ===
        info = {
            "action": action.name,
            "concept": self.kg.get_concept(self.current_concept).name,
            "result": result,
            "true_mastery_mean": float(self.student.state.true_mastery.mean()),
            "estimated_mastery_mean": float(self.estimated_mastery.mean()),
            "engagement": float(self.student.state.engagement),
            "step": self.step_count,
        }

        if terminated or truncated:
            # Use true mastery directly (less noisy than simulated test)
            posttest = float(self.student.state.true_mastery.mean())
            info["posttest_score"] = posttest
            info["learning_gain"] = posttest - self.pretest_score
            info["concepts_mastered"] = self.student.state.concepts_mastered
            info["total_reward"] = self.episode_reward

        self.episode_history.append(info)

        return obs, reward, terminated, truncated, info

    def _execute_action(self, action: TutorAction) -> dict:
        """
        Execute a tutoring action on the student.

        Each action type has a different effect:
        - TEACH/EXPLAIN: Direct instruction (no question asked)
        - PRACTICE_*: Ask a question at the specified difficulty
        - REVIEW: Go over old material
        - ASSESS: Formal test question (no hints)
        """
        concept_id = self.current_concept
        result = {"action": action, "concept_id": concept_id}

        if action == TutorAction.TEACH:
            self.student.receive_teaching(concept_id)
            result["type"] = "teaching"
            result["correct"] = None  # No question asked

        elif action == TutorAction.EXPLAIN:
            # Explanation is like teaching but more detailed (slightly more effective)
            self.student.receive_teaching(concept_id)
            # Extra small boost from detailed explanation
            self.student.state.true_mastery[concept_id] = np.clip(
                self.student.state.true_mastery[concept_id] + 0.02, 0, 1
            )
            result["type"] = "explanation"
            result["correct"] = None

        elif action == TutorAction.REVIEW:
            self.student.receive_review(concept_id)
            result["type"] = "review"
            result["correct"] = None

        elif action in (TutorAction.PRACTICE_EASY, TutorAction.PRACTICE_MEDIUM, TutorAction.PRACTICE_HARD):
            difficulty = {
                TutorAction.PRACTICE_EASY: Difficulty.EASY,
                TutorAction.PRACTICE_MEDIUM: Difficulty.MEDIUM,
                TutorAction.PRACTICE_HARD: Difficulty.HARD,
            }[action]

            # Pick a random question type
            q_type = QuestionType(np.random.randint(0, 3))
            question = self.question_bank.generate_question(concept_id, difficulty, q_type)

            correct = self.student.answer_question(question)
            result["type"] = "practice"
            result["correct"] = correct
            result["difficulty"] = difficulty.name
            result["question"] = question.text

            # Update tutor's estimate based on student's answer
            self._update_mastery_estimate(concept_id, correct, difficulty)

            # Track recent accuracy
            self.recent_correct.append(1.0 if correct else 0.0)
            if len(self.recent_correct) > 5:
                self.recent_correct.pop(0)

        elif action == TutorAction.ASSESS:
            question = self.question_bank.generate_question(
                concept_id, Difficulty.MEDIUM, QuestionType.PROCEDURAL
            )
            correct = self.student.answer_question(question, hint_given=False)
            result["type"] = "assessment"
            result["correct"] = correct

            # Assessment gives more accurate mastery estimate
            self._update_mastery_estimate(concept_id, correct, Difficulty.MEDIUM, assessment=True)

            self.recent_correct.append(1.0 if correct else 0.0)
            if len(self.recent_correct) > 5:
                self.recent_correct.pop(0)

        return result

    def _update_mastery_estimate(
        self,
        concept_id: int,
        correct: bool,
        difficulty: Difficulty,
        assessment: bool = False,
    ):
        """
        Update the tutor's ESTIMATE of student mastery (not the true mastery).

        This is Bayesian updating: we update our belief based on evidence.
        - Correct answer → increase estimate (more if harder question)
        - Wrong answer → decrease estimate (more if easier question)
        - Assessment mode → larger updates (more informative)

        The gap between estimate and true mastery is what makes the
        problem challenging — the tutor is always working with uncertainty.
        """
        current = self.estimated_mastery[concept_id]

        if correct:
            # How much to increase depends on difficulty
            # Correct on hard = very informative; correct on easy = less so
            update = 0.1 + 0.05 * (difficulty.value - 1)
        else:
            # Wrong on easy = very informative; wrong on hard = less so
            update = -(0.1 + 0.05 * (3 - difficulty.value))

        # Assessments are more reliable signals
        if assessment:
            update *= 1.5

        self.estimated_mastery[concept_id] = np.clip(current + update, 0.0, 1.0)

    def _update_concept_focus(self):
        """
        Decide which concept to focus on next.

        Strategy: focus on the most "ready" concept — one where:
        1. Prerequisites are met (student has the foundation)
        2. Student hasn't mastered it yet (room to grow)
        3. It's the lowest-tier unmastered concept (build from bottom up)
        4. FIX: Also consider concepts that haven't been visited much
        """
        ready = self.kg.get_ready_concepts(self.estimated_mastery, threshold=0.7)

        if not ready:
            # All concepts mastered or none ready — find weakest with met prereqs
            all_concepts = list(range(self.kg.num_concepts))
            unmastered = [c for c in all_concepts if self.estimated_mastery[c] < 0.7]
            if unmastered:
                self.current_concept = min(unmastered, key=lambda c: self.estimated_mastery[c])
            else:
                self.current_concept = int(np.argmin(self.estimated_mastery))
            return

        # Score each ready concept: prioritize low mastery AND low visit count
        def concept_score(c):
            mastery_need = 1.0 - self.estimated_mastery[c]  # Higher = more needed
            visit_penalty = self.concept_visit_counts.get(c, 0) * 0.1  # Less visited = better
            return mastery_need - visit_penalty

        best_ready = max(ready, key=concept_score)
        self.current_concept = best_ready

    def _calculate_reward(self, action: TutorAction, result: dict) -> float:
        """
        Calculate reward signal for the RL agent.

        === Reward Design Philosophy (REVISED) ===

        V2 FIXES: The original reward function let the agent "hack" by spamming
        REVIEW (safe reward, no risk). The fix:
        1. Make LEARNING GAIN the dominant signal (30x weight, up from 10x)
        2. PENALIZE action repetition (no more spamming one action)
        3. BONUS for using practice/teach on new concepts (productive actions)
        4. REDUCE engagement weight (was too high, encouraged safe play)
        5. Add CONCEPT DIVERSITY bonus (visit different concepts)
        """
        reward = 0.0
        student_state = self.student.state
        action_enum = TutorAction(action)

        # Track action for repetition penalty
        self.action_history.append(action)
        cid = result["concept_id"]
        self.concept_visit_counts[cid] = self.concept_visit_counts.get(cid, 0) + 1

        # === 1. LEARNING GAIN (DOMINANT signal — weight 30x) ===
        mastery_now = student_state.true_mastery.mean()
        if len(self.episode_history) > 0:
            prev_mastery = self.episode_history[-1].get("true_mastery_mean", mastery_now)
            learning_delta = mastery_now - prev_mastery
            reward += learning_delta * 30.0  # 3x stronger than before

        # === 2. PER-CONCEPT mastery improvement (rewards focused teaching) ===
        if len(self.episode_history) > 0:
            concept_mastery_now = student_state.true_mastery[cid]
            # Reward any positive change in the current concept's mastery
            reward += max(0, concept_mastery_now - 0.3) * 0.1  # Small bonus for progress

        # === 3. MASTERY THRESHOLD BONUS (big reward for crossing 0.7) ===
        if student_state.true_mastery[cid] >= 0.7:
            if self.concept_visit_counts.get(cid, 0) <= 2:  # First time mastering
                reward += 3.0

        # === 4. ACTION REPETITION PENALTY (prevents spamming) ===
        if len(self.action_history) >= 3:
            last_3 = self.action_history[-3:]
            if last_3[0] == last_3[1] == last_3[2]:
                reward -= 0.5  # Heavy penalty for doing the same thing 3x in a row

        # === 5. PRODUCTIVE ACTION BONUS ===
        # Practice and teaching are PRODUCTIVE (they can cause real learning)
        # Review is SAFE but less productive — no bonus
        if action_enum in (TutorAction.TEACH, TutorAction.EXPLAIN):
            reward += 0.05  # Small bonus for instruction
        elif action_enum in (TutorAction.PRACTICE_EASY, TutorAction.PRACTICE_MEDIUM, TutorAction.PRACTICE_HARD):
            reward += 0.1  # Larger bonus — practice is the best way to learn
        elif action_enum == TutorAction.ASSESS:
            reward += 0.05  # Assessment is productive (gives information)
        elif action_enum == TutorAction.REVIEW:
            reward -= 0.05  # Small penalty to discourage over-reviewing

        # === 6. CORRECT ANSWER BONUS (scaled by difficulty) ===
        if result.get("correct") is True:
            diff_val = {"EASY": 1, "MEDIUM": 2, "HARD": 3}.get(result.get("difficulty", "MEDIUM"), 2)
            reward += 0.05 * diff_val  # Harder correct answers worth more
        elif result.get("correct") is False:
            reward -= 0.02  # Small penalty for wrong (don't punish exploration)

        # === 7. ENGAGEMENT (reduced weight — was causing safe-play behavior) ===
        engagement = student_state.engagement
        reward += 0.1 * (engagement - 0.5)  # Down from 0.3

        # === 8. EFFICIENCY PENALTY ===
        reward -= 0.01  # Small cost per step

        # === 9. CONCEPT DIVERSITY BONUS ===
        unique_concepts = len(self.concept_visit_counts)
        if unique_concepts > 3:
            reward += 0.02 * unique_concepts  # Reward visiting more concepts

        return reward

    def _check_mastery(self) -> bool:
        """Check if the student has mastered all concepts (session goal met!)."""
        return self.kg.mastery_percentage(self.student.state.true_mastery, 0.7) >= 0.9

    def _get_observation(self) -> np.ndarray:
        """
        Build the observation vector that the tutor sees.

        Layout (24 dimensions):
          [0:15]  — Estimated mastery per concept (0.0 to 1.0)
          [15:20] — Recent accuracy (last 5 answers, padded with 0.5)
          [20]    — Engagement estimate (0.0 to 1.0)
          [21]    — Session progress (0.0 to 1.0)
          [22]    — Current concept (normalized to 0.0–1.0)
          [23]    — Fraction of concepts mastered (0.0 to 1.0)
        """
        obs = np.zeros(self.obs_size, dtype=np.float32)

        # Estimated mastery per concept
        if self.estimated_mastery is not None:
            obs[:self.kg.num_concepts] = self.estimated_mastery

        # Recent accuracy (pad with 0.5 = "unknown" if fewer than 5 answers)
        recent = self.recent_correct[-5:] if self.recent_correct else []
        padded = [0.5] * (5 - len(recent)) + recent
        obs[self.kg.num_concepts:self.kg.num_concepts + 5] = padded

        # Engagement estimate (with noise — tutor can't see exact engagement)
        if self.student:
            noisy_engagement = np.clip(
                self.student.state.engagement + np.random.normal(0, 0.05),
                0, 1,
            )
            obs[20] = noisy_engagement

        # Session progress (0 at start, 1 at end)
        obs[21] = self.step_count / self.max_steps

        # Current concept (normalized)
        obs[22] = self.current_concept / max(self.kg.num_concepts - 1, 1)

        # Fraction mastered
        if self.estimated_mastery is not None:
            obs[23] = np.mean(self.estimated_mastery >= 0.7)

        return obs

    def render(self):
        """Display the current state in human-readable format."""
        if self.render_mode == "ansi" or self.render_mode == "human":
            return self._render_text()
        return None

    def _render_text(self) -> str:
        """Generate text representation of current state."""
        if self.student is None:
            return "Environment not initialized. Call reset() first."

        lines = [
            f"=== Tutoring Session (Step {self.step_count}/{self.max_steps}) ===",
            f"Student type: {self.student_archetype}",
            f"Engagement: {'█' * int(self.student.state.engagement * 10)}{'░' * (10 - int(self.student.state.engagement * 10))} {self.student.state.engagement:.0%}",
            f"Current focus: {self.kg.get_concept(self.current_concept).name}",
            f"Concepts mastered: {self.student.state.concepts_mastered}/{self.kg.num_concepts}",
            "",
            "Mastery Map:",
        ]

        for cid in range(self.kg.num_concepts):
            concept = self.kg.get_concept(cid)
            true_m = self.student.state.true_mastery[cid]
            est_m = self.estimated_mastery[cid]
            bar = '█' * int(true_m * 10) + '░' * (10 - int(true_m * 10))
            status = "✓" if true_m >= 0.7 else " "
            lines.append(
                f"  [{status}] {concept.name:<25} True: {bar} {true_m:.0%}  Est: {est_m:.0%}"
            )

        if self.recent_correct:
            recent_acc = sum(self.recent_correct) / len(self.recent_correct)
            lines.append(f"\nRecent accuracy: {recent_acc:.0%}")

        output = "\n".join(lines)
        if self.render_mode == "human":
            print(output)
        return output


# === Factory function for easy creation ===
def make_tutoring_env(**kwargs) -> TutoringEnv:
    """Create a tutoring environment with default settings."""
    return TutoringEnv(**kwargs)