# AdaptTutor: Adaptive Multi-Agent Tutoring System with Reinforcement Learning

> Solving Bloom's 2-Sigma Problem — achieving personalized tutoring at scale using multi-agent reinforcement learning.

## The Problem

Research shows that personalized 1-on-1 tutoring produces **2 standard deviations** better learning outcomes than traditional classroom instruction (Bloom, 1984). However, personal tutoring is prohibitively expensive — only 10% of students have access. This system demonstrates how reinforcement learning can create tutoring agents that **learn to teach effectively**, adapting to each student's unique learning profile.

## Architecture

```
┌─────────────────────────────────────────────────┐
│              SESSION MANAGER                     │
│         (Orchestrates all agents)                │
│                                                  │
│  ┌──────────────┐     ┌──────────────────────┐  │
│  │  COORDINATOR  │     │  KNOWLEDGE TRACKER   │  │
│  │   (PPO Agent) │◄────│  (Bayesian Updater)  │  │
│  └──────┬───────┘     └──────────────────────┘  │
│         │                                        │
│  ┌──────▼───────┐     ┌──────────────────────┐  │
│  │   QUESTION    │     │   HINT PROVIDER      │  │
│  │   SELECTOR    │     │   (Rule-Based)       │  │
│  │  (Thompson    │     │                      │  │
│  │   Sampling)   │     │                      │  │
│  └──────┬───────┘     └──────────┬───────────┘  │
│         │                        │               │
│         ▼                        ▼               │
│  ┌────────────────────────────────────────────┐  │
│  │           TUTORING ENVIRONMENT              │  │
│  │  (Gymnasium Interface + BKT Student Model)  │  │
│  └────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
```

## RL Techniques

| Technique | Agent | Purpose | Details |
|-----------|-------|---------|---------|
| **PPO** (Policy Gradient) | Coordinator | Learns optimal session strategy | When to teach, practice, review, or assess |
| **Thompson Sampling** (Contextual Bandit) | Question Selector | Learns optimal question selection | Balances exploration/exploitation across 9 question types |

## Key Features

- **4 Specialized Agents**: Coordinator, Question Selector, Hint Provider, Knowledge Tracker
- **15 Math Concepts**: From Number Sense to Introductory Calculus with prerequisite dependencies
- **4 Student Archetypes**: Fast, Average, Struggling, and Inconsistent learners using BKT
- **Gymnasium-Compatible Environment**: Standard RL interface compatible with any library
- **3 Baselines for Comparison**: Random, Fixed Curriculum, Rule-Based Adaptive
- **Statistical Evaluation**: Welch's t-test, Cohen's d effect sizes, confidence intervals
- **Interactive Streamlit Demo**: Web-based visualization of tutoring sessions

## Quick Start

### Installation

```bash
pip install -e .
```

### Run Tests

```bash
python -m pytest tests/ -v
```

### Train the System

```bash
python experiments/train_full_system.py
```

### Run Full Evaluation (Train + Baselines + Plots)

```bash
python experiments/evaluate.py
```

### Interactive Demo

```bash
streamlit run demo/streamlit_app.py
```

## Project Structure

```
RL-AI/
├── config/default_config.yaml         # All hyperparameters
├── src/adapt_tutor/
│   ├── environment/
│   │   ├── knowledge_graph.py         # 15-concept math curriculum DAG
│   │   ├── question_bank.py           # Question generation (3 difficulties × 3 types)
│   │   ├── student_model.py           # Simulated student (Bayesian Knowledge Tracing)
│   │   └── tutoring_env.py            # Gymnasium environment
│   ├── agents/
│   │   ├── coordinator.py             # PPO-based session strategy agent
│   │   ├── question_selector.py       # Thompson Sampling question agent
│   │   ├── hint_agent.py              # Rule-based hint provider
│   │   └── assessment_agent.py        # Bayesian knowledge tracker
│   ├── rl/
│   │   ├── ppo.py                     # PPO algorithm implementation
│   │   ├── contextual_bandit.py       # Thompson Sampling implementation
│   │   └── networks.py                # Actor-Critic and Bandit neural networks
│   ├── orchestrator/
│   │   └── session_manager.py         # Multi-agent coordination
│   └── evaluation/
│       ├── baselines.py               # Random, Fixed Curriculum, Rule-Based
│       ├── metrics.py                 # Statistical metrics and tests
│       └── visualization.py           # Publication-quality plots
├── experiments/
│   ├── train_full_system.py           # Training script
│   └── evaluate.py                    # Full evaluation pipeline
├── tests/                             # 46 tests (100% pass rate)
└── demo/
    └── streamlit_app.py               # Interactive web demo
```

## Evaluation Metrics

- **Learning Gain**: Posttest - Pretest score improvement
- **Normalized Learning Gain**: Ceiling-adjusted improvement (Hake, 1998)
- **Engagement**: Average student engagement throughout the session
- **Efficiency**: Learning gain per tutoring step
- **Adaptivity Score**: Performance consistency across student types
- **Estimation Error**: Knowledge tracker accuracy vs. true mastery

## Ethical Considerations

1. **Equity**: Automated tutoring should supplement, not replace, human teachers
2. **Student Privacy**: Student models contain sensitive learning data
3. **Bias**: RL optimization for average performance may disadvantage atypical learners
4. **Transparency**: Students should know when they're interacting with an AI tutor
5. **Over-reliance**: Risk of students becoming dependent on AI scaffolding
6. **Evaluation Validity**: Simulated students ≠ real students; real deployment requires IRB approval

## References

- Bloom, B. S. (1984). "The 2 sigma problem: The search for methods of group instruction as effective as one-to-one tutoring." Educational Researcher.
- Corbett, A. T. & Anderson, J. R. (1994). "Knowledge tracing: Modeling the acquisition of procedural knowledge." User Modeling and User-Adapted Interaction.
- Schulman, J. et al. (2017). "Proximal Policy Optimization Algorithms." arXiv:1707.06347.
- Thompson, W. R. (1933). "On the likelihood that one unknown probability exceeds another." Biometrika.
- Vygotsky, L. S. (1978). "Mind in Society: The Development of Higher Psychological Processes."