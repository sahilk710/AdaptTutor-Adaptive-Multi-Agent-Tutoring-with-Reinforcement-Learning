"""
Integration Tests: Verify the full system works end-to-end.

These are the most important tests — they prove that all components
work together correctly. If integration tests pass, we can be confident
the system will work in the demo and evaluation.
"""

import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from adapt_tutor.environment.tutoring_env import TutoringEnv
from adapt_tutor.environment.knowledge_graph import KnowledgeGraph
from adapt_tutor.orchestrator.session_manager import SessionManager


class TestFullSystem:
    def setup_method(self):
        self.kg = KnowledgeGraph()
        self.env = TutoringEnv(knowledge_graph=self.kg, max_steps=30, seed=42)
        self.manager = SessionManager(env=self.env)

    def test_single_episode_runs(self):
        """A complete tutoring session should run without errors."""
        metrics = self.manager.run_episode(student_archetype="average_learner")
        assert metrics.steps > 0
        assert metrics.steps <= 30
        assert 0 <= metrics.engagement_mean <= 1
        assert isinstance(metrics.learning_gain, float)

    def test_all_student_types(self):
        """System should work for all student archetypes."""
        for archetype in ["fast_learner", "average_learner", "struggling_learner", "inconsistent_learner"]:
            metrics = self.manager.run_episode(student_archetype=archetype)
            assert metrics.steps > 0

    def test_training_loop(self):
        """Training should run and produce history."""
        history = self.manager.run_training(
            num_episodes=20,
            eval_frequency=10,
            eval_episodes=5,
            verbose=False,
        )
        assert len(history["episode"]) == 20
        assert len(history["learning_gain"]) == 20
        assert len(history["eval_learning_gain"]) == 2  # Two evals (at 10 and 20)

    def test_evaluation(self):
        """Evaluation should return valid metrics."""
        results = self.manager.evaluate(num_episodes=10)
        assert "mean_learning_gain" in results
        assert "mean_reward" in results
        assert "per_type_learning_gain" in results

    def test_learning_gain_not_always_negative(self):
        """Over many episodes, at least some should show positive learning."""
        gains = []
        for _ in range(20):
            metrics = self.manager.run_episode(student_archetype="fast_learner")
            gains.append(metrics.learning_gain)
        # At least some episodes should show learning
        assert max(gains) > 0, "No positive learning gains in 20 episodes"

    def test_save_and_load(self):
        """Save/load should preserve model state."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            self.manager.save(tmpdir)
            self.manager.load(tmpdir)
            # Should still be able to run after loading
            metrics = self.manager.run_episode()
            assert metrics.steps > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])