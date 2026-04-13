"""
Knowledge Graph: The curriculum map for our math tutor.

Think of this as a "skill tree" in a video game — you must unlock basic skills
before you can access advanced ones. For example:
  Addition → Multiplication → Algebra → Quadratic Equations

Each concept (node) has:
  - Prerequisites: what you must know first
  - Difficulty tier: how hard it is overall
  - Description: what the concept covers

The graph ensures the tutor never tries to teach calculus to someone
who hasn't learned algebra yet.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class Concept:
    """A single math concept in the curriculum."""

    id: int
    name: str
    description: str
    difficulty_tier: int  # 0=foundational, 1=intermediate, 2=advanced, 3=expert
    prerequisites: list[int] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"Concept({self.id}: {self.name}, tier={self.difficulty_tier})"


class KnowledgeGraph:
    """
    Directed Acyclic Graph (DAG) of math concepts.

    Why a DAG? Because learning is one-directional — you build on what you know.
    There are no circular dependencies (you don't need calculus to learn addition).

    This graph is used by:
    - The Coordinator Agent: to decide what to teach next
    - The Knowledge Tracker: to estimate what the student knows
    - The Question Selector: to pick appropriate questions
    """

    def __init__(self):
        self.concepts: dict[int, Concept] = {}
        self.adjacency: dict[int, list[int]] = {}  # concept_id -> list of concepts it unlocks
        self._build_math_curriculum()

    def _build_math_curriculum(self):
        """
        Build a realistic math curriculum from basic arithmetic to introductory calculus.

        This covers a progression a real student might follow from elementary
        school through early college. 15 concepts organized in 4 tiers.

        Tier 0 (Foundational):  Things you learn first — no prerequisites
        Tier 1 (Intermediate):  Build on the basics
        Tier 2 (Advanced):      Need several intermediate concepts
        Tier 3 (Expert):        The hardest topics
        """
        curriculum = [
            # === Tier 0: Foundational (no prerequisites) ===
            Concept(0, "Number Sense", "Understanding numbers, counting, and place value", 0),
            Concept(1, "Addition & Subtraction", "Basic arithmetic operations", 0),
            Concept(2, "Fractions Basics", "Understanding parts of a whole", 0),

            # === Tier 1: Intermediate ===
            Concept(3, "Multiplication & Division", "Repeated addition and sharing equally", 1, [1]),
            Concept(4, "Decimal Numbers", "Fractions in base-10 notation", 1, [2]),
            Concept(5, "Ratios & Proportions", "Comparing quantities", 1, [2, 3]),

            # === Tier 2: Advanced ===
            Concept(6, "Linear Equations", "Solving equations like 2x + 3 = 7", 2, [3]),
            Concept(7, "Exponents & Roots", "Powers and square roots", 2, [3]),
            Concept(8, "Geometry Basics", "Shapes, area, perimeter", 2, [3, 4]),
            Concept(9, "Statistics & Probability", "Mean, median, basic probability", 2, [5]),

            # === Tier 3: Expert ===
            Concept(10, "Quadratic Equations", "Equations like x² + 2x - 3 = 0", 3, [6, 7]),
            Concept(11, "Systems of Equations", "Solving multiple equations simultaneously", 3, [6]),
            Concept(12, "Polynomials", "Expressions with multiple terms and powers", 3, [7, 6]),
            Concept(13, "Trigonometry Basics", "Sin, cos, tan and right triangles", 3, [8, 7]),
            Concept(14, "Intro to Calculus", "Limits and basic derivatives", 3, [10, 12]),
        ]

        for concept in curriculum:
            self.concepts[concept.id] = concept
            self.adjacency[concept.id] = []

        # Build forward edges (concept -> what it unlocks)
        for concept in curriculum:
            for prereq_id in concept.prerequisites:
                self.adjacency[prereq_id].append(concept.id)

    @property
    def num_concepts(self) -> int:
        return len(self.concepts)

    def get_concept(self, concept_id: int) -> Concept:
        return self.concepts[concept_id]

    def get_prerequisites(self, concept_id: int) -> list[int]:
        """What must be known before learning this concept?"""
        return self.concepts[concept_id].prerequisites

    def get_unlocked_by(self, concept_id: int) -> list[int]:
        """What concepts does mastering this one unlock?"""
        return self.adjacency[concept_id]

    def get_ready_concepts(self, mastery: np.ndarray, threshold: float = 0.7) -> list[int]:
        """
        Given a student's mastery vector, which concepts are they READY to learn?

        A concept is "ready" if:
        1. The student hasn't mastered it yet (mastery < threshold)
        2. All prerequisites ARE mastered (mastery >= threshold)

        This is like checking which levels in a game you can play —
        you need to beat the previous levels first.

        Args:
            mastery: Array of shape (num_concepts,) with values in [0, 1]
            threshold: Minimum mastery level to consider a concept "known"

        Returns:
            List of concept IDs the student is ready to learn
        """
        ready = []
        for cid, concept in self.concepts.items():
            if mastery[cid] >= threshold:
                continue  # Already mastered
            prereqs_met = all(mastery[p] >= threshold for p in concept.prerequisites)
            if prereqs_met:
                ready.append(cid)
        return ready

    def get_concepts_by_tier(self, tier: int) -> list[int]:
        """Get all concepts at a specific difficulty tier."""
        return [cid for cid, c in self.concepts.items() if c.difficulty_tier == tier]

    def topological_order(self) -> list[int]:
        """
        Return concepts in a valid teaching order (prerequisites before dependents).
        This is the "default" curriculum order if we didn't have RL.
        """
        visited = set()
        order = []

        def dfs(node: int):
            if node in visited:
                return
            visited.add(node)
            for prereq in self.concepts[node].prerequisites:
                dfs(prereq)
            order.append(node)

        for cid in self.concepts:
            dfs(cid)
        return order

    def get_concept_depth(self, concept_id: int) -> int:
        """How many layers of prerequisites deep is this concept?"""
        if not self.concepts[concept_id].prerequisites:
            return 0
        return 1 + max(
            self.get_concept_depth(p) for p in self.concepts[concept_id].prerequisites
        )

    def mastery_percentage(self, mastery: np.ndarray, threshold: float = 0.7) -> float:
        """What fraction of the curriculum has the student mastered?"""
        return float(np.mean(mastery >= threshold))