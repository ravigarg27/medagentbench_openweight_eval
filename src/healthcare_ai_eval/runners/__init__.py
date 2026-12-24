"""Benchmark runner adapters."""

from healthcare_ai_eval.runners.base import BaseBenchmarkRunner
from healthcare_ai_eval.runners.healthbench import HealthBenchRunner
from healthcare_ai_eval.runners.medagentbench import MedAgentBenchRunner
from healthcare_ai_eval.runners.physicianbench import PhysicianBenchRunner

__all__ = [
    "BaseBenchmarkRunner",
    "HealthBenchRunner",
    "MedAgentBenchRunner",
    "PhysicianBenchRunner",
]
