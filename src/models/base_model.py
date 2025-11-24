"""
Base Model Interface for LLM Comparison Framework

This module defines the abstract base class that all LLM model implementations
must inherit from, ensuring consistent interface across different providers.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import time
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelResponse:
    """Standardized response object from any LLM model."""

    model_name: str
    prompt: str
    response: str
    tokens_used: Dict[str, int]  # {'input': n, 'output': m}
    latency_ms: float
    cost: float
    temperature: float
    timestamp: float
    metadata: Dict[str, Any]
    error: Optional[str] = None


class BaseLLMModel(ABC):
    """
    Abstract base class for all LLM model implementations.

    All model providers (OpenAI, Anthropic, HuggingFace) must implement
    this interface to ensure consistency across the evaluation framework.
    """

    def __init__(
        self,
        model_name: str,
        api_key: str,
        default_params: Optional[Dict[str, Any]] = None,
        cost_per_1k_tokens: Optional[Dict[str, float]] = None
    ):
        """
        Initialize the base model.

        Args:
            model_name: Name/identifier of the model
            api_key: API key for authentication
            default_params: Default parameters for API calls
            cost_per_1k_tokens: Cost structure {'input': x, 'output': y}
        """
        self.model_name = model_name
        self.api_key = api_key
        self.default_params = default_params or {}
        self.cost_per_1k_tokens = cost_per_1k_tokens or {'input': 0.0, 'output': 0.0}
        self.total_cost = 0.0
        self.total_tokens = {'input': 0, 'output': 0}
        self.request_count = 0

    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> ModelResponse:
        """
        Generate a response from the model.

        Args:
            prompt: The input prompt/question
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens in response
            **kwargs: Additional provider-specific parameters

        Returns:
            ModelResponse object with standardized response data
        """
        pass

    @abstractmethod
    def batch_generate(
        self,
        prompts: List[str],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> List[ModelResponse]:
        """
        Generate responses for multiple prompts.

        Args:
            prompts: List of input prompts
            temperature: Sampling temperature
            max_tokens: Maximum tokens per response
            **kwargs: Additional parameters

        Returns:
            List of ModelResponse objects
        """
        pass

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """
        Calculate the cost of a request based on token usage.

        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens

        Returns:
            Total cost in USD
        """
        input_cost = (input_tokens / 1000) * self.cost_per_1k_tokens['input']
        output_cost = (output_tokens / 1000) * self.cost_per_1k_tokens['output']
        return input_cost + output_cost

    def update_usage(self, input_tokens: int, output_tokens: int, cost: float):
        """
        Update cumulative usage statistics.

        Args:
            input_tokens: Input tokens used
            output_tokens: Output tokens used
            cost: Cost of this request
        """
        self.total_tokens['input'] += input_tokens
        self.total_tokens['output'] += output_tokens
        self.total_cost += cost
        self.request_count += 1

    def get_usage_stats(self) -> Dict[str, Any]:
        """
        Get cumulative usage statistics.

        Returns:
            Dictionary with usage statistics
        """
        return {
            'model_name': self.model_name,
            'total_requests': self.request_count,
            'total_tokens': self.total_tokens,
            'total_cost_usd': round(self.total_cost, 4),
            'avg_cost_per_request': round(
                self.total_cost / max(self.request_count, 1), 4
            )
        }

    def reset_usage_stats(self):
        """Reset all usage statistics."""
        self.total_cost = 0.0
        self.total_tokens = {'input': 0, 'output': 0}
        self.request_count = 0

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model_name})"

    def __repr__(self) -> str:
        return self.__str__()
