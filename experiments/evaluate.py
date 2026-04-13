"""
Evaluation Script: Run all experiments and generate results.

=== What this script does ===

1. Trains the RL tutor system
2. Runs all 3 baselines on the same students
3. Compares RL vs. baselines with statistical tests
4. Generates all plots and saves results
5. Prints a summary table

This is the script that produces the RESULTS section of your report.

=== How to run ===

  python experiments/evaluate.py
"""

import sys
import os
import json
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from adapt_tutor.environment.tutoring_env import TutoringEnv
from adapt_tutor.environment.knowledge_graph import KnowledgeGraph
from adapt_tutor.orchestrator.session_manager import SessionManager
from adapt_tutor.evaluation.baselines import (
    RandomBaseline,
    FixedCurriculumBaseline,
    RuleBasedAdaptiveBaseline,
    run_baseline,
)
from adapt_tutor.evaluation.metrics import statistical_comparison
from adapt_tutor.evaluation.visualization import (
    plot_learning_curves,
    plot_baseline_comparison,
    plot_action_distribution,
    plot_mastery_progression,
    plot_statistical_comparison,
)


def main():
    print("=" * 70)
    print("  AdaptTutor: Complete Evaluation Pipeline")
    print("=" * 70)
    print()

    output_dir = "results/"
    plot_dir = os.path.join(output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    seed = 42
    np.random.seed(seed)

    student_types = ["average_learner", "fast_learner", "struggling_learner", "inconsistent_learner"]
    num_eval = 100

    # ================================================================
    # Phase 1: Train the RL system
    # ================================================================
    print("Phase 1: Training RL Tutor...")
    print("-" * 40)

    kg = KnowledgeGraph()
    env = TutoringEnv(knowledge_graph=kg, max_steps=50, seed=seed)
    manager = SessionManager(env=env)

    start = time.time()
    history = manager.run_training(
        num_episodes=2000,
        eval_frequency=100,
        eval_episodes=50,
        student_types=student_types,
        verbose=True,
    )
    train_time = time.time() - start

    # Final RL evaluation
    print("\nFinal RL Evaluation...")
    rl_results = manager.evaluate(num_episodes=num_eval, student_types=student_types)

    # ================================================================
    # Phase 2: Run Baselines
    # ================================================================
    print("\nPhase 2: Running Baselines...")
    print("-" * 40)

    baselines = [
        RandomBaseline(seed=seed),
        FixedCurriculumBaseline(),
        RuleBasedAdaptiveBaseline(),
    ]

    baseline_results = []
    for bl in baselines:
        print(f"  Running {bl.name}...")
        result = run_baseline(bl, num_episodes=num_eval, student_types=student_types, seed=seed)
        baseline_results.append(result)
        print(f"    Learning Gain: {result['mean_learning_gain']:.4f} ± {result['std_learning_gain']:.4f}")

    # ================================================================
    # Phase 3: Statistical Comparisons
    # ================================================================
    print("\nPhase 3: Statistical Analysis...")
    print("-" * 40)

    comparisons = []
    for bl_result in baseline_results:
        comparison = statistical_comparison(
            rl_results["raw"]["learning_gains"],
            bl_result["raw"]["learning_gains"],
        )
        comparison["name"] = bl_result["name"]
        comparisons.append(comparison)

        sig = "***" if comparison["p_value"] < 0.001 else "**" if comparison["p_value"] < 0.01 else "*" if comparison["p_value"] < 0.05 else "ns"
        print(
            f"  vs {bl_result['name']:<20}: "
            f"Δ = {comparison['mean_difference']:+.4f}, "
            f"d = {comparison['cohens_d']:.2f} ({comparison['effect_size']}), "
            f"p = {comparison['p_value']:.4f} {sig}"
        )

    # ================================================================
    # Phase 4: Generate Visualizations
    # ================================================================
    print("\nPhase 4: Generating Plots...")
    print("-" * 40)

    plot_learning_curves(history, save_path=f"{plot_dir}/learning_curves.png")
    plot_baseline_comparison(rl_results, baseline_results, save_path=f"{plot_dir}/baseline_comparison.png")
    plot_statistical_comparison(comparisons, save_path=f"{plot_dir}/statistical_comparison.png")

    # Get action distribution from the last few sessions
    if manager.session_metrics:
        all_actions = {}
        for m in manager.session_metrics[-100:]:
            for action, count in m.actions_taken.items():
                all_actions[action] = all_actions.get(action, 0) + count
        plot_action_distribution(all_actions, save_path=f"{plot_dir}/action_distribution.png")

    # Mastery progression from a sample session
    if manager.knowledge_tracker.mastery_history:
        concept_names = [kg.get_concept(i).name for i in range(kg.num_concepts)]
        plot_mastery_progression(
            manager.knowledge_tracker.mastery_history,
            concept_names,
            save_path=f"{plot_dir}/mastery_progression.png",
        )

    # ================================================================
    # Phase 5: Summary Report
    # ================================================================
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)

    print(f"\n  {'Strategy':<25} {'Learning Gain':>15} {'Engagement':>12} {'Concepts':>10}")
    print("  " + "-" * 62)

    print(
        f"  {'AdaptTutor (RL)':<25} "
        f"{rl_results['mean_learning_gain']:>11.4f} ± {rl_results['std_learning_gain']:.3f}"
        f" {rl_results['mean_engagement']:>11.1%}"
        f" {rl_results['mean_concepts_mastered']:>9.1f}"
    )

    for bl_result in baseline_results:
        print(
            f"  {bl_result['name']:<25} "
            f"{bl_result['mean_learning_gain']:>11.4f} ± {bl_result['std_learning_gain']:.3f}"
            f" {bl_result['mean_engagement']:>11.1%}"
            f" {bl_result['mean_concepts_mastered']:>9.1f}"
        )

    print(f"\n  Training time: {train_time:.1f}s ({train_time/60:.1f} min)")
    print(f"  Results saved to: {output_dir}")
    print(f"  Plots saved to: {plot_dir}")

    # Save JSON results
    all_results = {
        "rl": {k: v for k, v in rl_results.items() if k != "raw"},
        "baselines": [{k: v for k, v in bl.items() if k != "raw"} for bl in baseline_results],
        "comparisons": comparisons,
        "training_time_seconds": train_time,
    }
    with open(os.path.join(output_dir, "all_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    # Save training history
    serializable_history = {}
    for key, values in history.items():
        serializable_history[key] = [
            float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v
            for v in values
        ]
    with open(os.path.join(output_dir, "training_history.json"), "w") as f:
        json.dump(serializable_history, f, indent=2)

    print("\n  Done! All results and visualizations saved.")
    print("=" * 70)


if __name__ == "__main__":
    main()