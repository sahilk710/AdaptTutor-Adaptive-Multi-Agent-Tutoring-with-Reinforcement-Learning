"""
Tests for the tutoring environment and its components.

These tests verify that:
1. The knowledge graph is valid (no cycles, correct prerequisites)
2. The question bank generates valid questions
3. The student model behaves correctly
4. The Gymnasium environment follows the standard interface
"""

import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from adapt_tutor.environment.knowledge_graph import KnowledgeGraph
from adapt_tutor.environment.question_bank import QuestionBank, Difficulty, QuestionType
from adapt_tutor.environment.student_model import StudentModel
from adapt_tutor.environment.tutoring_env import TutoringEnv, TutorAction


class TestKnowledgeGraph:
    def setup_method(self):
        self.kg = KnowledgeGraph()

    def test_has_15_concepts(self):
        assert self.kg.num_concepts == 15

    def test_no_circular_dependencies(self):
        """Prerequisite graph must be a DAG (no cycles)."""
        visited = set()
        path = set()

        def has_cycle(node):
            visited.add(node)
            path.add(node)
            for prereq in self.kg.get_prerequisites(node):
                if prereq not in visited:
                    if has_cycle(prereq):
                        return True
                elif prereq in path:
                    return True
            path.discard(node)
            return False

        for cid in range(self.kg.num_concepts):
            if cid not in visited:
                assert not has_cycle(cid), f"Cycle detected involving concept {cid}"

    def test_topological_order_valid(self):
        """Topological order must list prerequisites before dependents."""
        order = self.kg.topological_order()
        assert len(order) == self.kg.num_concepts
        seen = set()
        for cid in order:
            for prereq in self.kg.get_prerequisites(cid):
                assert prereq in seen, f"Concept {cid} appears before prerequisite {prereq}"
            seen.add(cid)

    def test_ready_concepts_respects_prerequisites(self):
        mastery = np.zeros(self.kg.num_concepts)
        ready = self.kg.get_ready_concepts(mastery, threshold=0.7)
        # Only foundational concepts (no prerequisites) should be ready
        for cid in ready:
            assert len(self.kg.get_prerequisites(cid)) == 0 or all(
                mastery[p] >= 0.7 for p in self.kg.get_prerequisites(cid)
            )

    def test_mastery_percentage(self):
        mastery = np.ones(self.kg.num_concepts)
        assert self.kg.mastery_percentage(mastery, 0.7) == 1.0
        mastery = np.zeros(self.kg.num_concepts)
        assert self.kg.mastery_percentage(mastery, 0.7) == 0.0


class TestQuestionBank:
    def setup_method(self):
        self.qb = QuestionBank(seed=42)

    def test_generates_questions_for_all_concepts(self):
        for cid in range(15):
            q = self.qb.generate_question(cid, Difficulty.MEDIUM, QuestionType.PROCEDURAL)
            assert q.concept_id == cid
            assert q.text  # Not empty
            assert q.answer  # Not empty

    def test_all_difficulty_type_combinations(self):
        for diff in Difficulty:
            for qtype in QuestionType:
                q = self.qb.generate_question(0, diff, qtype)
                assert q.difficulty == diff
                assert q.question_type == qtype

    def test_arm_index_mapping(self):
        assert self.qb.get_num_arms() == 9
        for arm in range(9):
            diff, qtype = self.qb.arm_to_config(arm)
            assert isinstance(diff, Difficulty)
            assert isinstance(qtype, QuestionType)


class TestStudentModel:
    def setup_method(self):
        self.kg = KnowledgeGraph()

    def test_all_archetypes_work(self):
        for archetype in ["fast_learner", "average_learner", "struggling_learner", "inconsistent_learner"]:
            student = StudentModel(self.kg, archetype=archetype, seed=42)
            assert student.state.true_mastery.shape == (15,)
            assert student.state.engagement > 0

    def test_student_can_answer_questions(self):
        student = StudentModel(self.kg, seed=42)
        qb = QuestionBank(seed=42)
        q = qb.generate_question(0, Difficulty.EASY, QuestionType.PROCEDURAL)
        result = student.answer_question(q)
        assert result in (True, False)

    def test_engagement_decreases_over_time(self):
        student = StudentModel(self.kg, seed=42)
        qb = QuestionBank(seed=42)
        initial_engagement = student.state.engagement
        for _ in range(10):
            q = qb.generate_question(0, Difficulty.HARD, QuestionType.PROCEDURAL)
            student.answer_question(q)
        # Engagement should generally decrease (not guaranteed per-step but over 10 steps)
        assert student.state.engagement <= initial_engagement

    def test_pretest_score_in_range(self):
        student = StudentModel(self.kg, seed=42)
        score = student.get_pretest_score()
        assert 0 <= score <= 1


class TestTutoringEnv:
    def setup_method(self):
        self.env = TutoringEnv(seed=42)

    def test_reset_returns_valid_observation(self):
        obs, info = self.env.reset()
        assert obs.shape == (24,)
        assert all(0 <= v <= 1 for v in obs)
        assert "pretest_score" in info

    def test_step_returns_correct_format(self):
        self.env.reset()
        obs, reward, terminated, truncated, info = self.env.step(0)
        assert obs.shape == (24,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_all_actions_work(self):
        self.env.reset()
        for action in TutorAction:
            obs, reward, terminated, truncated, info = self.env.step(action.value)
            if terminated or truncated:
                self.env.reset()

    def test_session_terminates(self):
        """Session must end within max_steps."""
        self.env.reset()
        for _ in range(self.env.max_steps + 10):
            _, _, terminated, truncated, _ = self.env.step(0)
            if terminated or truncated:
                break
        assert terminated or truncated

    def test_render_works(self):
        env = TutoringEnv(render_mode="ansi", seed=42)
        env.reset()
        env.step(0)
        output = env.render()
        assert isinstance(output, str)
        assert "Tutoring Session" in output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])