"""
Question Bank: The collection of math questions our tutor can ask.

Think of this as a giant filing cabinet of flashcards. Each drawer is labeled
by topic (e.g., "Addition") and difficulty (Easy/Medium/Hard). The Question
Selector agent reaches into the right drawer and picks a card.

Each question has:
  - A concept it tests (e.g., "Linear Equations")
  - A difficulty level (1-3)
  - A question type (conceptual, procedural, or applied)
  - The actual question text and answer

Why 3 question types?
  - Conceptual: "What does X mean?" → tests understanding
  - Procedural: "Solve this problem" → tests skill
  - Applied: "Real-world word problem" → tests transfer

This variety is important because students might understand a concept
but struggle with applying it, or vice versa.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import IntEnum


class Difficulty(IntEnum):
    EASY = 1
    MEDIUM = 2
    HARD = 3


class QuestionType(IntEnum):
    CONCEPTUAL = 0   # Tests understanding ("What is...")
    PROCEDURAL = 1   # Tests execution ("Solve...")
    APPLIED = 2      # Tests real-world transfer ("A store sells...")


@dataclass
class Question:
    """A single question from the bank."""

    concept_id: int
    difficulty: Difficulty
    question_type: QuestionType
    text: str
    answer: str
    hint: str

    @property
    def arm_index(self) -> int:
        """
        Map this question to a bandit arm index.
        3 difficulties × 3 types = 9 possible arms.
        This is used by the Thompson Sampling agent.
        """
        return self.difficulty.value - 1 + 3 * self.question_type.value


class QuestionBank:
    """
    Generates and stores math questions for each concept.

    Why generate questions instead of having a fixed set?
    1. We never run out of questions (important for long training)
    2. Each question is slightly different, preventing memorization
    3. We can control difficulty precisely

    The bank covers all 15 concepts × 3 difficulties × 3 types = 135 question templates.
    """

    # Question templates organized by concept_id
    # Each template has: (question_format, answer_format, hint)
    TEMPLATES: dict[int, dict] = {
        # --- Tier 0: Foundational ---
        0: {  # Number Sense
            "name": "Number Sense",
            "conceptual": [
                ("Which number is larger: {a} or {b}?", "{ans}", "Count up from the smaller one"),
                ("What digit is in the tens place of {n}?", "{ans}", "The tens place is the second digit from the right"),
            ],
            "procedural": [
                ("Count by {step} from {start}: what comes after {last}?", "{ans}", "Add {step} to {last}"),
                ("Round {n} to the nearest ten.", "{ans}", "Look at the ones digit — is it 5 or more?"),
            ],
            "applied": [
                ("You have {a} apples and your friend has {b}. Who has more?", "{ans}", "Compare the two numbers"),
            ],
        },
        1: {  # Addition & Subtraction
            "name": "Addition & Subtraction",
            "conceptual": [
                ("If you add zero to any number, what happens?", "It stays the same", "Zero is the identity element for addition"),
            ],
            "procedural": [
                ("What is {a} + {b}?", "{ans}", "Try counting up from the larger number"),
                ("What is {a} - {b}?", "{ans}", "Try counting down from {a}"),
            ],
            "applied": [
                ("You have {a} candies and get {b} more. How many now?", "{ans}", "This is an addition problem"),
                ("You have {a} stickers and give away {b}. How many left?", "{ans}", "This is a subtraction problem"),
            ],
        },
        2: {  # Fractions Basics
            "name": "Fractions Basics",
            "conceptual": [
                ("What does the fraction {a}/{b} mean?", "{a} parts out of {b} equal parts", "Think of cutting a pizza into {b} slices"),
            ],
            "procedural": [
                ("Simplify the fraction {a}/{b}.", "{ans}", "Find the largest number that divides both {a} and {b}"),
                ("Which is larger: {a}/{b} or {c}/{d}?", "{ans}", "Try converting to the same denominator"),
            ],
            "applied": [
                ("A pizza is cut into {b} slices. You eat {a}. What fraction did you eat?", "{a}/{b}", "Count the slices you ate out of total"),
            ],
        },
        3: {  # Multiplication & Division
            "name": "Multiplication & Division",
            "conceptual": [
                ("What does {a} × {b} mean?", "Adding {a} together {b} times", "Multiplication is repeated addition"),
            ],
            "procedural": [
                ("What is {a} × {b}?", "{ans}", "Think of {b} groups of {a}"),
                ("What is {a} ÷ {b}?", "{ans}", "How many groups of {b} fit in {a}?"),
            ],
            "applied": [
                ("{a} students each need {b} pencils. How many pencils total?", "{ans}", "Each student needs the same amount — use multiplication"),
            ],
        },
        4: {  # Decimal Numbers
            "name": "Decimal Numbers",
            "conceptual": [
                ("What does the decimal 0.{a} represent as a fraction?", "{a}/10", "The first decimal place is tenths"),
            ],
            "procedural": [
                ("Convert {a}/{b} to a decimal.", "{ans}", "Divide {a} by {b}"),
                ("What is {a} + {b}? (decimal addition)", "{ans}", "Line up the decimal points"),
            ],
            "applied": [
                ("An item costs ${a}. You pay ${b}. What's your change?", "${ans}", "Subtract the cost from what you paid"),
            ],
        },
        5: {  # Ratios & Proportions
            "name": "Ratios & Proportions",
            "conceptual": [
                ("What does a ratio of {a}:{b} mean?", "For every {a} of one thing, there are {b} of another", "Ratios compare two quantities"),
            ],
            "procedural": [
                ("Simplify the ratio {a}:{b}.", "{ans}", "Divide both numbers by their GCD"),
                ("If {a}/{b} = x/{c}, what is x?", "{ans}", "Cross-multiply: x = {a} × {c} ÷ {b}"),
            ],
            "applied": [
                ("A recipe needs {a} cups of flour for {b} cookies. How much for {c} cookies?", "{ans}", "Set up a proportion"),
            ],
        },
        6: {  # Linear Equations
            "name": "Linear Equations",
            "conceptual": [
                ("In the equation {a}x + {b} = {c}, what does x represent?", "An unknown value we need to find", "x is the variable we solve for"),
            ],
            "procedural": [
                ("Solve: {a}x + {b} = {c}", "x = {ans}", "First subtract {b} from both sides, then divide by {a}"),
                ("Solve: {a}x - {b} = {c}", "x = {ans}", "First add {b} to both sides, then divide by {a}"),
            ],
            "applied": [
                ("A taxi charges ${a} base + ${b}/mile. You paid ${c}. How many miles?", "{ans} miles", "Set up: {a} + {b}m = {c}, solve for m"),
            ],
        },
        7: {  # Exponents & Roots
            "name": "Exponents & Roots",
            "conceptual": [
                ("What does {a}^{b} mean?", "Multiply {a} by itself {b} times", "The exponent tells you how many times to multiply"),
            ],
            "procedural": [
                ("Calculate {a}^{b}.", "{ans}", "Multiply {a} by itself {b} times"),
                ("What is √{a}?", "{ans}", "What number times itself equals {a}?"),
            ],
            "applied": [
                ("A population doubles every year. Starting with {a}, how many after {b} years?", "{ans}", "Use {a} × 2^{b}"),
            ],
        },
        8: {  # Geometry Basics
            "name": "Geometry Basics",
            "conceptual": [
                ("What is the difference between area and perimeter?", "Area measures inside space, perimeter measures the boundary", "Area = how much paint, Perimeter = how much fence"),
            ],
            "procedural": [
                ("Find the area of a rectangle with length {a} and width {b}.", "{ans}", "Area = length × width"),
                ("Find the perimeter of a rectangle with length {a} and width {b}.", "{ans}", "Perimeter = 2 × (length + width)"),
            ],
            "applied": [
                ("A garden is {a}m by {b}m. How much fencing do you need?", "{ans}m", "Fencing goes around the outside — that's the perimeter"),
            ],
        },
        9: {  # Statistics & Probability
            "name": "Statistics & Probability",
            "conceptual": [
                ("What is the difference between mean and median?", "Mean is the average, median is the middle value", "Mean: add all, divide by count. Median: sort and find middle"),
            ],
            "procedural": [
                ("Find the mean of: {nums}.", "{ans}", "Add all numbers, then divide by how many there are"),
                ("A bag has {a} red and {b} blue marbles. P(red)?", "{ans}", "P(red) = red marbles ÷ total marbles"),
            ],
            "applied": [
                ("Test scores: {nums}. What's the class average?", "{ans}", "Add all scores and divide by the number of students"),
            ],
        },
        10: {  # Quadratic Equations
            "name": "Quadratic Equations",
            "conceptual": [
                ("How many solutions can a quadratic equation have?", "0, 1, or 2 real solutions", "Think about where a parabola crosses the x-axis"),
            ],
            "procedural": [
                ("Solve: x² - {a}x + {b} = 0", "x = {ans1} or x = {ans2}", "Try factoring: find two numbers that multiply to {b} and add to -{a}"),
                ("Solve: x² = {a}", "x = ±{ans}", "Take the square root of both sides"),
            ],
            "applied": [
                ("A ball's height is h = -{a}t² + {b}t. When does it hit the ground?", "t = {ans}", "Set h = 0 and solve for t"),
            ],
        },
        11: {  # Systems of Equations
            "name": "Systems of Equations",
            "conceptual": [
                ("What does it mean to 'solve a system of equations'?", "Find values that satisfy ALL equations simultaneously", "The solution is where the lines intersect on a graph"),
            ],
            "procedural": [
                ("Solve: x + y = {a}, x - y = {b}", "x = {ans_x}, y = {ans_y}", "Add the equations to eliminate y"),
            ],
            "applied": [
                ("Adult tickets ${a}, child ${b}. {c} tickets total cost ${d}. How many of each?", "{ans}", "Let a = adults, c = children. Set up two equations"),
            ],
        },
        12: {  # Polynomials
            "name": "Polynomials",
            "conceptual": [
                ("What is the degree of a polynomial?", "The highest exponent of the variable", "In 3x² + 2x + 1, the degree is 2"),
            ],
            "procedural": [
                ("Expand: (x + {a})(x + {b})", "x² + {sum}x + {prod}", "Use FOIL: First, Outer, Inner, Last"),
                ("Factor: x² + {sum}x + {prod}", "(x + {a})(x + {b})", "Find two numbers that add to {sum} and multiply to {prod}"),
            ],
            "applied": [
                ("A box has length (x+{a}), width (x+{b}), height 1. Write the area polynomial.", "{ans}", "Area = length × width, expand the expression"),
            ],
        },
        13: {  # Trigonometry Basics
            "name": "Trigonometry Basics",
            "conceptual": [
                ("What does SOH-CAH-TOA stand for?", "Sin=Opposite/Hypotenuse, Cos=Adjacent/Hypotenuse, Tan=Opposite/Adjacent", "It's a memory trick for the trig ratios"),
            ],
            "procedural": [
                ("In a right triangle with opposite={a} and hypotenuse={b}, find sin(θ).", "{ans}", "sin(θ) = opposite / hypotenuse"),
                ("Find cos(θ) if adjacent={a} and hypotenuse={b}.", "{ans}", "cos(θ) = adjacent / hypotenuse"),
            ],
            "applied": [
                ("A {a}m ladder leans at angle θ against a wall. If sin(θ)={b}, how high does it reach?", "{ans}m", "height = ladder × sin(θ)"),
            ],
        },
        14: {  # Intro to Calculus
            "name": "Intro to Calculus",
            "conceptual": [
                ("What does a derivative tell you?", "The rate of change — how fast something is changing at a specific point", "Think of it as the slope of the curve at that point"),
            ],
            "procedural": [
                ("Find the derivative of f(x) = {a}x^{b}.", "f'(x) = {ans}", "Use the power rule: bring down the exponent, subtract 1"),
                ("Find the derivative of f(x) = {a}x² + {b}x + {c}.", "f'(x) = {ans}", "Differentiate each term using the power rule"),
            ],
            "applied": [
                ("Position is s(t) = {a}t² + {b}t. What's the velocity at t={c}?", "{ans}", "Velocity = derivative of position. Find s'(t), then plug in t={c}"),
            ],
        },
    }

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def generate_question(
        self,
        concept_id: int,
        difficulty: Difficulty,
        question_type: QuestionType,
    ) -> Question:
        """
        Generate a question for the given concept, difficulty, and type.

        The difficulty affects the numbers used:
          - EASY: small, friendly numbers (single digits)
          - MEDIUM: moderate numbers (double digits)
          - HARD: larger numbers or trickier combinations

        Returns a fully formed Question object with text, answer, and hint.
        """
        templates = self.TEMPLATES[concept_id]

        type_key = {
            QuestionType.CONCEPTUAL: "conceptual",
            QuestionType.PROCEDURAL: "procedural",
            QuestionType.APPLIED: "applied",
        }[question_type]

        type_templates = templates[type_key]
        template_q, template_a, template_h = self.rng.choice(type_templates)

        # Generate numbers appropriate to difficulty and concept
        params = self._generate_params(concept_id, difficulty)

        # Fill in the template
        try:
            text = template_q.format(**params)
            answer = template_a.format(**params)
            hint = template_h.format(**params)
        except (KeyError, IndexError):
            # Fallback for templates that don't use all params
            text = template_q
            answer = template_a
            hint = template_h

        return Question(
            concept_id=concept_id,
            difficulty=difficulty,
            question_type=question_type,
            text=text,
            answer=answer,
            hint=hint,
        )

    def _generate_params(self, concept_id: int, difficulty: Difficulty) -> dict:
        """
        Generate random numbers for question templates based on difficulty.

        Easy = small friendly numbers, Hard = larger trickier numbers.
        This is a key part of adaptive difficulty!
        """
        rng = self.rng

        # Difficulty multipliers
        if difficulty == Difficulty.EASY:
            lo, hi = 1, 10
        elif difficulty == Difficulty.MEDIUM:
            lo, hi = 5, 25
        else:
            lo, hi = 10, 50

        a = rng.randint(lo, hi)
        b = rng.randint(lo, hi)
        c = rng.randint(lo, hi)
        d = rng.randint(max(1, lo), hi)

        # Ensure b != 0 for division-related concepts
        if b == 0:
            b = 1

        params = {
            "a": a,
            "b": b,
            "c": c,
            "d": d,
            "n": rng.randint(lo * 10, hi * 10),
            "step": rng.choice([2, 3, 5, 10]),
            "start": rng.randint(0, 20),
            "last": rng.randint(lo, hi),
            "ans": a + b,  # Default; overridden below per concept
        }

        # Concept-specific answer computation
        if concept_id == 0:  # Number Sense
            params["ans"] = max(a, b)
        elif concept_id == 1:  # Addition & Subtraction
            params["ans"] = a + b
        elif concept_id == 2:  # Fractions
            from math import gcd
            g = gcd(a, b) if b != 0 else 1
            params["ans"] = f"{a // g}/{b // g}"
        elif concept_id == 3:  # Multiplication & Division
            params["ans"] = a * b
        elif concept_id == 4:  # Decimals
            params["a"] = round(a + rng.random(), 2)
            params["b"] = round(b + rng.random(), 2)
            params["ans"] = round(params["a"] + params["b"], 2)
        elif concept_id == 5:  # Ratios
            from math import gcd
            g = gcd(a, b)
            params["ans"] = f"{a // g}:{b // g}"
        elif concept_id == 6:  # Linear Equations
            # ax + b = c → x = (c - b) / a
            params["a"] = rng.randint(2, 6) if difficulty != Difficulty.EASY else 1
            params["b"] = rng.randint(1, 10)
            x_val = rng.randint(1, 10)
            params["c"] = params["a"] * x_val + params["b"]
            params["ans"] = x_val
        elif concept_id == 7:  # Exponents
            base = rng.randint(2, 5)
            exp = rng.randint(2, 3) if difficulty == Difficulty.EASY else rng.randint(2, 4)
            params["a"] = base
            params["b"] = exp
            params["ans"] = base ** exp
        elif concept_id == 8:  # Geometry
            params["ans"] = a * b  # Area of rectangle
        elif concept_id == 9:  # Statistics
            nums = [rng.randint(lo, hi) for _ in range(5)]
            params["nums"] = ", ".join(map(str, nums))
            params["ans"] = round(sum(nums) / len(nums), 1)
        elif concept_id == 10:  # Quadratic
            r1 = rng.randint(1, 6)
            r2 = rng.randint(1, 6)
            params["a"] = r1 + r2  # sum of roots
            params["b"] = r1 * r2  # product of roots
            params["ans1"] = r1
            params["ans2"] = r2
            params["ans"] = f"{r1}, {r2}"
        elif concept_id == 11:  # Systems
            x_val = rng.randint(1, 10)
            y_val = rng.randint(1, 10)
            params["a"] = x_val + y_val
            params["b"] = x_val - y_val
            params["ans_x"] = x_val
            params["ans_y"] = y_val
            params["ans"] = f"x={x_val}, y={y_val}"
        elif concept_id == 12:  # Polynomials
            params["a"] = rng.randint(1, 6)
            params["b"] = rng.randint(1, 6)
            params["sum"] = params["a"] + params["b"]
            params["prod"] = params["a"] * params["b"]
            params["ans"] = f"x² + {params['sum']}x + {params['prod']}"
        elif concept_id == 13:  # Trigonometry
            # Use Pythagorean triples for clean answers
            triples = [(3, 4, 5), (5, 12, 13), (8, 15, 17)]
            triple = rng.choice(triples)
            params["a"] = triple[0]  # opposite or adjacent
            params["b"] = triple[2]  # hypotenuse
            params["ans"] = f"{triple[0]}/{triple[2]}"
        elif concept_id == 14:  # Calculus
            coef = rng.randint(1, 5)
            exp = rng.randint(2, 4)
            params["a"] = coef
            params["b"] = exp
            params["c"] = rng.randint(1, 5)
            params["ans"] = f"{coef * exp}x^{exp - 1}"

        return params

    def get_num_arms(self) -> int:
        """Total number of bandit arms: 3 difficulties × 3 types = 9."""
        return len(Difficulty) * len(QuestionType)

    def arm_to_config(self, arm_index: int) -> tuple[Difficulty, QuestionType]:
        """Convert a bandit arm index to (difficulty, question_type)."""
        diff_idx = arm_index % 3
        type_idx = arm_index // 3
        return Difficulty(diff_idx + 1), QuestionType(type_idx)