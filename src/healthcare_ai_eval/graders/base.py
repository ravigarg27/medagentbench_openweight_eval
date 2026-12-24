"""Abstract grader interface decoupled from trajectory generation."""

from __future__ import annotations

from abc import ABC, abstractmethod

from healthcare_ai_eval.schemas import GradingResult, TrajectoryRecord


class BaseGrader(ABC):
    """Grade saved TrajectoryRecord objects offline so generation and judging stay separate."""

    grader_name: str

    @abstractmethod
    def grade(self, trajectory: TrajectoryRecord) -> GradingResult:
        """Evaluate a single TrajectoryRecord and return a GradingResult."""
