"""
Evaluation Metrics: Numbers that prove our system works.

=== Why metrics matter ===

"My tutor works great!" — Not convincing.
"My tutor achieves 0.23 ± 0.04 learning gain with p < 0.001
 compared to 0.08 ± 0.06 for the baseline" — Very convincing.

Rigorous metrics with statistical tests are what separate top-25%
projects from average ones.

=== Our Metrics ===

1. Learning Gain: Posttest - Pretest score (the gold standard in education)
2. Normalized Learning Gain: Accounts for ceiling effects
3. Engagement Score: Average engagement throughout the session
4. Efficiency: Learning gain per step (time efficiency)
5. Adaptivity: Performance gap between student types
6. Estimation Accuracy: How well the tracker estimates true mastery
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from typing import Optional


def learning_gain(pretest: float, posttest: float) -> float:
    """
    Raw learning gain: how much the student improved.

    This is the most important metric in educational research.
    A positive value means the student learned; negative means they got confused.
    """
    return posttest - pretest


def normalized_learning_gain(pretest: float, posttest: float) -> float:
    """
    Normalized learning gain (Hake, 1998).

    Accounts for the "ceiling effect": a student who starts at 90% can't
    improve as much as one who starts at 10%. Normalization levels the field.

    Formula: (posttest - pretest) / (1.0 - pretest)

    Values: 0 to 1 (higher is better)
    - < 0.3: low learning
    - 0.3-0.7: medium learning
    - > 0.7: high learning
    """
    if pretest >= 1.0:
        return 0.0  # Already perfect, can't improve
    return (posttest - pretest) / (1.0 - pretest)


def efficiency_score(learning_gain: float, steps: int) -> float:
    """
    Learning efficiency: how much learning per unit of time.

    A tutor that achieves the same learning gain in fewer steps is better.
    """
    if steps == 0:
        return 0.0
    return learning_gain / steps


def adaptivity_score(per_type_gains: dict[str, float]) -> float:
    """
    Adaptivity score: how well the tutor handles different student types.

    A truly adaptive tutor should work well for ALL student types.
    High variance across types = not adaptive enough.
    Low variance = equally good for everyone.

    Score: 1 / (1 + coefficient of variation)
    Values: 0 to 1 (higher is better)
    """
    gains = list(per_type_gains.values())
    if not gains:
        return 0.0

    mean_gain = np.mean(gains)
    std_gain = np.std(gains)

    if mean_gain <= 0:
        return 0.0

    cv = std_gain / mean_gain  # Coefficient of variation
    return 1.0 / (1.0 + cv)


def statistical_comparison(
    system_gains: list[float],
    baseline_gains: list[float],
    confidence: float = 0.95,
) -> dict:
    """
    Compare our system to a baseline with statistical rigor.

    Uses a Welch's t-test (doesn't assume equal variances) to determine
    if the difference is statistically significant.

    Returns:
        Dictionary with t-statistic, p-value, effect size (Cohen's d),
        confidence interval, and whether the difference is significant.
    """
    sys_arr = np.array(system_gains)
    base_arr = np.array(baseline_gains)

    # Welch's t-test
    t_stat, p_value = stats.ttest_ind(sys_arr, base_arr, equal_var=False)

    # Effect size (Cohen's d)
    pooled_std = np.sqrt(
        (np.var(sys_arr) * (len(sys_arr) - 1) + np.var(base_arr) * (len(base_arr) - 1))
        / (len(sys_arr) + len(base_arr) - 2)
    )
    cohens_d = (np.mean(sys_arr) - np.mean(base_arr)) / max(pooled_std, 1e-8)

    # Confidence interval for the difference
    diff = np.mean(sys_arr) - np.mean(base_arr)
    se = np.sqrt(np.var(sys_arr) / len(sys_arr) + np.var(base_arr) / len(base_arr))
    z = stats.norm.ppf((1 + confidence) / 2)
    ci_low = diff - z * se
    ci_high = diff + z * se

    # Interpret effect size
    if abs(cohens_d) < 0.2:
        effect_interpretation = "negligible"
    elif abs(cohens_d) < 0.5:
        effect_interpretation = "small"
    elif abs(cohens_d) < 0.8:
        effect_interpretation = "medium"
    else:
        effect_interpretation = "large"

    alpha = 1 - confidence
    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "significant": p_value < alpha,
        "cohens_d": float(cohens_d),
        "effect_size": effect_interpretation,
        "mean_difference": float(diff),
        "confidence_interval": (float(ci_low), float(ci_high)),
        "system_mean": float(np.mean(sys_arr)),
        "system_std": float(np.std(sys_arr)),
        "baseline_mean": float(np.mean(base_arr)),
        "baseline_std": float(np.std(base_arr)),
    }


def compute_all_metrics(
    session_metrics: list,
    baseline_results: Optional[dict] = None,
) -> dict:
    """
    Compute a comprehensive set of metrics for the evaluation report.

    This function produces the numbers that go in the Technical Report.
    """
    learning_gains = [m.learning_gain for m in session_metrics]
    rewards = [m.total_reward for m in session_metrics]
    engagements = [m.engagement_mean for m in session_metrics]
    concepts = [m.concepts_mastered for m in session_metrics]
    accuracies = [m.accuracy for m in session_metrics]
    steps = [m.steps for m in session_metrics]

    # Basic metrics
    metrics = {
        "learning_gain": {
            "mean": float(np.mean(learning_gains)),
            "std": float(np.std(learning_gains)),
            "median": float(np.median(learning_gains)),
            "min": float(np.min(learning_gains)),
            "max": float(np.max(learning_gains)),
        },
        "reward": {
            "mean": float(np.mean(rewards)),
            "std": float(np.std(rewards)),
        },
        "engagement": {
            "mean": float(np.mean(engagements)),
            "std": float(np.std(engagements)),
        },
        "concepts_mastered": {
            "mean": float(np.mean(concepts)),
            "std": float(np.std(concepts)),
        },
        "accuracy": {
            "mean": float(np.mean(accuracies)),
            "std": float(np.std(accuracies)),
        },
        "efficiency": {
            "mean": float(np.mean([lg / max(s, 1) for lg, s in zip(learning_gains, steps)])),
        },
    }

    # Statistical comparison with baseline
    if baseline_results is not None:
        metrics["vs_baseline"] = statistical_comparison(
            learning_gains,
            baseline_results["raw"]["learning_gains"],
        )

    return metrics