"""
Multi-Model LLM Comparison Research Framework

A comprehensive framework for evaluating and comparing Large Language Models
across multiple dimensions including bias detection, consistency analysis,
response quality, and edge case handling.
"""

__version__ = "1.0.0"
__author__ = "LLM Comparison Research Team"
__license__ = "MIT"

# Make key classes easily accessible
from .main import EvaluationOrchestrator
from .visualization import ReportGenerator

__all__ = [
    'EvaluationOrchestrator',
    'ReportGenerator',
    '__version__'
]
