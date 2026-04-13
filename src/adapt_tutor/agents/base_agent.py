"""
Base Agent: The template that all our agents follow.

Every agent in the system has the same basic interface:
  - observe(): Look at the current state
  - act(): Decide what to do
  - update(): Learn from what happened

This is like a job description template — it ensures all team members
can communicate with each other through a common protocol.

Why use a base class? So the orchestrator doesn't need to know the
internal details of each agent. It just calls observe() → act() → update()
on whichever agent is appropriate. This is called "polymorphism" in
software engineering.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseAgent(ABC):
    """Abstract base class for all agents in the tutoring system."""

    def __init__(self, name: str):
        self.name = name
        self.step_count = 0

    @abstractmethod
    def observe(self, state: dict[str, Any]) -> None:
        """Process the current environment state."""
        ...

    @abstractmethod
    def act(self, state: dict[str, Any]) -> Any:
        """Choose an action based on the current state."""
        ...

    @abstractmethod
    def update(self, state: dict[str, Any], action: Any, result: dict[str, Any]) -> None:
        """Learn from the outcome of an action."""
        ...

    def reset(self) -> None:
        """Reset the agent for a new episode."""
        self.step_count = 0

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"