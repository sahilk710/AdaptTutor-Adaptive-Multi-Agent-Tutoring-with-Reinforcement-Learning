"""
Tests for the multi-agent system.

Verifies that:
1. Each agent follows the BaseAgent interface
2. The Coordinator makes valid action choices
3. The Question Selector produces valid questions
4. The Hint Provider follows its rules correctly
5. The Knowledge Tracker updates estimates properly
"""

import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from adapt_tutor.agents.coordinator import CoordinatorAgent
from adapt_tutor.agents.question_selector import QuestionSelectorAgent
from adapt_tutor.agents.hint_agent import HintProviderAgent
from adapt_tutor.agents.assessment_agent import KnowledgeTrackerAgent
from adapt_tutor.environment.knowledge_graph import KnowledgeGraph
from adapt_tutor.environment.tutoring_env import TutorAction


class TestCoordinatorAgent:
    def setup_method(self):
        self.agent = CoordinatorAgent(obs_size=24, num_actions=7)

    def test_selects_valid_action(self):
        obs = np.random.rand(24).astype(np.float32)
        action = self.agent.act({"observation": obs})
        assert 0 <= action < 7

    def test_action_distribution_sums_to_one(self):
        obs = np.random.rand(24).astype(np.float32)
        dist = self.agent.get_action_distribution(obs)
        assert abs(sum(dist.values()) - 1.0) < 0.01

    def test_reset_clears_state(self):
        obs = np.random.rand(24).astype(np.float32)
        self.agent.act({"observation": obs})
        self.agent.reset()
        assert len(self.agent.episode_actions) == 0


class TestQuestionSelectorAgent:
    def setup_method(self):
        self.agent = QuestionSelectorAgent(seed=42)

    def test_selects_question(self):
        state = {
            "estimated_mastery": np.full(15, 0.3, dtype=np.float32),
            "concept_id": 0,
            "engagement": 0.8,
            "recent_accuracy": 0.5,
        }
        question = self.agent.act(state)
        assert question.concept_id == 0
        assert question.text

    def test_tracks_selection_history(self):
        state = {
            "estimated_mastery": np.full(15, 0.3, dtype=np.float32),
            "concept_id": 0,
            "engagement": 0.8,
            "recent_accuracy": 0.5,
        }
        self.agent.act(state)
        assert len(self.agent.selection_history) == 1


class TestHintProviderAgent:
    def setup_method(self):
        self.agent = HintProviderAgent(max_hints_per_concept=3)

    def test_no_hint_during_assessment(self):
        decision = self.agent.act({
            "concept_id": 0,
            "is_assessment": True,
            "engagement": 0.8,
            "is_first_attempt": False,
        })
        assert not decision.should_hint

    def test_hint_after_consecutive_wrong(self):
        # Simulate 2 wrong answers
        self.agent.update({"concept_id": 0}, None, {"correct": False})
        self.agent.update({"concept_id": 0}, None, {"correct": False})

        decision = self.agent.act({
            "concept_id": 0,
            "is_assessment": False,
            "engagement": 0.8,
            "is_first_attempt": False,
        })
        assert decision.should_hint

    def test_max_hints_respected(self):
        for _ in range(5):
            self.agent.update({"concept_id": 0}, None, {"correct": False})
            self.agent.act({
                "concept_id": 0,
                "is_assessment": False,
                "engagement": 0.8,
                "is_first_attempt": False,
            })

        # Should stop giving hints after max
        assert self.agent.hints_given.get(0, 0) <= 3

    def test_hint_on_low_engagement(self):
        decision = self.agent.act({
            "concept_id": 0,
            "is_assessment": False,
            "engagement": 0.2,  # Very low
            "is_first_attempt": False,
        })
        assert decision.should_hint


class TestKnowledgeTrackerAgent:
    def setup_method(self):
        self.kg = KnowledgeGraph()
        self.tracker = KnowledgeTrackerAgent(knowledge_graph=self.kg)

    def test_initial_mastery(self):
        mastery = self.tracker.act({})
        assert mastery.shape == (15,)
        assert np.allclose(mastery, 0.3)

    def test_correct_answer_increases_mastery(self):
        initial = self.tracker.mastery[0]
        self.tracker.update(
            {"concept_id": 0},
            None,
            {"correct": True, "concept_id": 0, "type": "practice", "difficulty": "MEDIUM"},
        )
        assert self.tracker.mastery[0] > initial

    def test_wrong_answer_decreases_mastery(self):
        initial = self.tracker.mastery[0]
        self.tracker.update(
            {"concept_id": 0},
            None,
            {"correct": False, "concept_id": 0, "type": "practice", "difficulty": "EASY"},
        )
        assert self.tracker.mastery[0] < initial

    def test_reset_restores_initial(self):
        self.tracker.update(
            {"concept_id": 0},
            None,
            {"correct": True, "concept_id": 0, "type": "practice", "difficulty": "MEDIUM"},
        )
        self.tracker.reset()
        assert np.allclose(self.tracker.mastery, 0.3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])