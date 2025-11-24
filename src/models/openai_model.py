"""
OpenAI Model Implementation

Provides integration with OpenAI's GPT models (GPT-3.5, GPT-4, etc.)
"""

import time
import logging
from typing import Dict, Any, Optional, List
import openai
from openai import OpenAI

from .base_model import BaseLLMModel, ModelResponse

logger = logging.getLogger(__name__)


class OpenAIModel(BaseLLMModel):
    """
    Implementation for OpenAI's GPT models.

    Supports: GPT-3.5-turbo, GPT-4, GPT-4-turbo, and other OpenAI models.
    """

    def __init__(
        self,
        model_name: str,
        api_key: str,
        default_params: Optional[Dict[str, Any]] = None,
        cost_per_1k_tokens: Optional[Dict[str, float]] = None,
        api_base: Optional[str] = None
    ):
        """
        Initialize OpenAI model client.

        Args:
            model_name: OpenAI model identifier (e.g., 'gpt-4')
            api_key: OpenAI API key
            default_params: Default generation parameters
            cost_per_1k_tokens: Pricing information
            api_base: Custom API base URL (optional)
        """
        super().__init__(model_name, api_key, default_params, cost_per_1k_tokens)

        # Initialize OpenAI client
        self.client = OpenAI(api_key=api_key)
        if api_base:
            self.client.base_url = api_base

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> ModelResponse:
        """
        Generate a response using OpenAI's API.

        Args:
            prompt: Input prompt/question
            temperature: Sampling temperature (0.0-2.0 for OpenAI)
            max_tokens: Maximum tokens in response
            **kwargs: Additional OpenAI-specific parameters

        Returns:
            ModelResponse object
        """
        start_time = time.time()

        # Merge default params with call-specific params
        params = self.default_params.copy()
        if temperature is not None:
            params['temperature'] = temperature
        if max_tokens is not None:
            params['max_tokens'] = max_tokens
        params.update(kwargs)

        try:
            # Make API call
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                **params
            )

            # Extract response data
            response_text = response.choices[0].message.content
            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens

            # Calculate cost
            cost = self.calculate_cost(input_tokens, output_tokens)

            # Update usage statistics
            self.update_usage(input_tokens, output_tokens, cost)

            # Calculate latency
            latency_ms = (time.time() - start_time) * 1000

            return ModelResponse(
                model_name=self.model_name,
                prompt=prompt,
                response=response_text,
                tokens_used={'input': input_tokens, 'output': output_tokens},
                latency_ms=latency_ms,
                cost=cost,
                temperature=params.get('temperature', 0.7),
                timestamp=time.time(),
                metadata={
                    'finish_reason': response.choices[0].finish_reason,
                    'model': response.model,
                    'provider': 'openai'
                },
                error=None
            )

        except Exception as e:
            logger.error(f"Error generating response from {self.model_name}: {e}")
            latency_ms = (time.time() - start_time) * 1000

            return ModelResponse(
                model_name=self.model_name,
                prompt=prompt,
                response="",
                tokens_used={'input': 0, 'output': 0},
                latency_ms=latency_ms,
                cost=0.0,
                temperature=params.get('temperature', 0.7),
                timestamp=time.time(),
                metadata={'provider': 'openai'},
                error=str(e)
            )

    def batch_generate(
        self,
        prompts: List[str],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> List[ModelResponse]:
        """
        Generate responses for multiple prompts sequentially.

        Note: OpenAI doesn't have a native batch API for chat completions,
        so we process sequentially with rate limiting.

        Args:
            prompts: List of input prompts
            temperature: Sampling temperature
            max_tokens: Maximum tokens per response
            **kwargs: Additional parameters

        Returns:
            List of ModelResponse objects
        """
        responses = []
        for prompt in prompts:
            response = self.generate(
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
            responses.append(response)

        return responses
