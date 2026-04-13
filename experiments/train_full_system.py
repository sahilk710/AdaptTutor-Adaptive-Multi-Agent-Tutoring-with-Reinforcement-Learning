"""
Full System Training Script.

=== What this script does ===

1. Creates the tutoring environment and all 4 agents
2. Trains them over many episodes (like many practice teaching sessions)
3. Evaluates periodically to track improvement
4. Saves the trained models and training history
5. Generates learning curves (plots showing improvement over time)

=== How to run ===

  python experiments/train_full_system.py

=== What you'll see ===

The script prints progress like:
  Episode 100/2000 | Train LG: 0.12 | Eval LG: 0.15 | Concepts: 3

Where:
  - LG = Learning Gain (how much the student improved)
  - Concepts = how many concepts the student mastered in one session
  - These numbers should GO UP over time (the tutor is getting better!)
"""

import sys
import os
import json
import time
import argparse
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from adapt_tutor.environment.tutoring_env import TutoringEnv
from adapt_tutor.environment.knowledge_graph import KnowledgeGraph
from adapt_tutor.orchestrator.session_manager import SessionManager
from adapt_tutor.utils.config import load_config


def train(config_path: str = None, verbose: bool = True):
    """
    Train the full AdaptTutor system.

    This is the main training function that:
    1. Sets up everything
    2. Runs training for N episodes
    3. Saves results
    """
    # === LOAD CONFIGURATION ===
    config = load_config(config_path)
    training_config = config.get("training", {})

    seed = training_config.get("seed", 42)
    num_episodes = training_config.get("num_episodes", 2000)
    eval_frequency = training_config.get("eval_frequency", 100)
    eval_episodes = training_config.get("eval_episodes", 50)
    save_dir = training_config.get("save_dir", "checkpoints/")
    log_dir = training_config.get("log_dir", "logs/")

    # Set random seeds for reproducibility
    np.random.seed(seed)

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("  AdaptTutor: Training Multi-Agent Tutoring System")
        print("=" * 60)
        print(f"  Episodes:       {num_episodes}")
        print(f"  Eval frequency: every {eval_frequency} episodes")
        print(f"  Eval episodes:  {eval_episodes}")
        print(f"  Random seed:    {seed}")
        print("=" * 60)
        print()

    # === CREATE THE SYSTEM ===
    kg = KnowledgeGraph()
    env = TutoringEnv(knowledge_graph=kg, max_steps=50, seed=seed)
    manager = SessionManager(env=env)

    start_time = time.time()

    # === TRAIN ===
    student_types = ["average_learner", "fast_learner", "struggling_learner", "inconsistent_learner"]

    history = manager.run_training(
        num_episodes=num_episodes,
        eval_frequency=eval_frequency,
        eval_episodes=eval_episodes,
        student_types=student_types,
        verbose=verbose,
    )

    elapsed = time.time() - start_time

    # === FINAL EVALUATION ===
    if verbose:
        print("\n" + "=" * 60)
        print("  Final Evaluation")
        print("=" * 60)

    final_eval = manager.evaluate(num_episodes=100, student_types=student_types)

    if verbose:
        print(f"  Mean Learning Gain:     {final_eval['mean_learning_gain']:.4f}")
        print(f"  Mean Reward:            {final_eval['mean_reward']:.2f}")
        print(f"  Mean Engagement:        {final_eval['mean_engagement']:.2%}")
        print(f"  Mean Concepts Mastered: {final_eval['mean_concepts_mastered']:.1f}")
        print(f"  Mean Accuracy:          {final_eval['mean_accuracy']:.2%}")
        print(f"  Mean Estimation Error:  {final_eval['mean_estimation_error']:.4f}")
        print()
        print("  Per Student Type:")
        for st, lg in final_eval["per_type_learning_gain"].items():
            print(f"    {st:<22} Learning Gain: {lg:.4f}")
        print()
        print(f"  Training Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
        print("=" * 60)

    # === SAVE EVERYTHING ===
    manager.save(save_dir)

    # Save training history
    # Convert numpy types to Python types for JSON serialization
    serializable_history = {}
    for key, values in history.items():
        serializable_history[key] = [
            float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v
            for v in values
        ]

    with open(os.path.join(log_dir, "training_history.json"), "w") as f:
        json.dump(serializable_history, f, indent=2)

    # Save final evaluation
    eval_serializable = {
        k: v for k, v in final_eval.items() if k != "raw"
    }
    with open(os.path.join(log_dir, "final_evaluation.json"), "w") as f:
        json.dump(eval_serializable, f, indent=2)

    if verbose:
        print(f"\n  Models saved to: {save_dir}")
        print(f"  Logs saved to:   {log_dir}")

    return history, final_eval


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AdaptTutor system")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    parser.add_argument("--quiet", action="store_true", help="Suppress output")
    args = parser.parse_args()

    train(config_path=args.config, verbose=not args.quiet)