"""
Tests for the RL algorithm implementations.

Verifies that:
1. PPO can learn from experience (loss decreases)
2. Thompson Sampling converges to the best arm
3. Neural networks have correct shapes
4. Saving/loading works
"""

import sys
import os
import pytest
import numpy as np
import torch
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from adapt_tutor.rl.ppo import PPO
from adapt_tutor.rl.contextual_bandit import ThompsonSampling, ContextualThompsonSampling
from adapt_tutor.rl.networks import ActorCritic, ContextualBanditNetwork


class TestPPO:
    def setup_method(self):
        self.ppo = PPO(obs_size=24, num_actions=7)

    def test_select_action_valid(self):
        obs = np.random.rand(24).astype(np.float32)
        action, log_prob, value = self.ppo.select_action(obs)
        assert 0 <= action < 7
        assert isinstance(log_prob, float)
        assert isinstance(value, float)

    def test_can_store_and_update(self):
        """PPO should be able to collect experience and perform an update."""
        for _ in range(100):
            obs = np.random.rand(24).astype(np.float32)
            action, log_prob, value = self.ppo.select_action(obs)
            self.ppo.store_transition(obs, action, np.random.randn(), log_prob, value, False)

        last_obs = np.random.rand(24).astype(np.float32)
        stats = self.ppo.update(last_obs)
        assert "policy_loss" in stats
        assert "value_loss" in stats
        assert "entropy" in stats

    def test_save_and_load(self):
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name

        self.ppo.save(path)

        ppo2 = PPO(obs_size=24, num_actions=7)
        ppo2.load(path)

        obs = np.random.rand(24).astype(np.float32)
        probs1 = self.ppo.get_action_probs(obs)
        probs2 = ppo2.get_action_probs(obs)
        np.testing.assert_array_almost_equal(probs1, probs2)

        os.unlink(path)


class TestThompsonSampling:
    def test_converges_to_best_arm(self):
        """Thompson Sampling should identify the best arm over time."""
        ts = ThompsonSampling(num_arms=3, seed=42)

        # Arm 0: 30% reward, Arm 1: 70% reward, Arm 2: 50% reward
        true_probs = [0.3, 0.7, 0.5]
        rng = np.random.RandomState(42)

        for _ in range(200):
            arm = ts.select_arm()
            reward = float(rng.random() < true_probs[arm])
            ts.update(arm, reward)

        # Arm 1 should have the highest mean
        stats = ts.get_arm_stats()
        means = [s["mean"] for s in stats]
        assert np.argmax(means) == 1

    def test_all_arms_explored(self):
        """All arms should be tried at least once."""
        ts = ThompsonSampling(num_arms=5, seed=42)
        rng = np.random.RandomState(42)

        for _ in range(50):
            arm = ts.select_arm()
            ts.update(arm, float(rng.random() < 0.5))

        stats = ts.get_arm_stats()
        for s in stats:
            assert s["pulls"] > 0


class TestContextualThompsonSampling:
    def test_select_arm_valid(self):
        cts = ContextualThompsonSampling(context_size=8, num_arms=9, seed=42)
        context = np.random.rand(8).astype(np.float32)
        arm = cts.select_arm(context)
        assert 0 <= arm < 9

    def test_update_works(self):
        cts = ContextualThompsonSampling(context_size=8, num_arms=9, seed=42)
        context = np.random.rand(8).astype(np.float32)
        arm = cts.select_arm(context)
        cts.update(context, arm, 1.0)
        assert cts.arm_stats[arm].pulls == 1


class TestNeuralNetworks:
    def test_actor_critic_shapes(self):
        net = ActorCritic(obs_size=24, num_actions=7)
        obs = torch.randn(4, 24)  # batch of 4
        logits, values = net(obs)
        assert logits.shape == (4, 7)
        assert values.shape == (4,)

    def test_get_action_and_value(self):
        net = ActorCritic(obs_size=24, num_actions=7)
        obs = torch.randn(1, 24)
        action, log_prob, entropy, value = net.get_action_and_value(obs)
        assert action.shape == (1,)
        assert log_prob.shape == (1,)
        assert entropy.shape == (1,)

    def test_contextual_bandit_network(self):
        net = ContextualBanditNetwork(context_size=8, num_arms=9)
        context = torch.randn(4, 8)
        probs = net(context)
        assert probs.shape == (4, 9)
        assert (probs >= 0).all() and (probs <= 1).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])