"""
Anthropic Model Implementation

Provides integration with Anthropic's Claude models (Sonnet, Opus, Haiku)
"""

import time
import logging
from typing import Dict, Any, Optional, List
import anthropic
from anthropic import Anthropic

from .base_model import BaseLLMModel, ModelResponse

logger = logging.getLogger(__name__)


class AnthropicModel(BaseLLMModel):
    """
    Implementation for Anthropic's Claude models.

    Supports: Claude 3 Sonnet, Claude 3 Opus, Claude 3 Haiku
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
        Initialize Anthropic model client.

        Args:
            model_name: Anthropic model identifier (e.g., 'claude-3-sonnet-20240229')
            api_key: Anthropic API key
            default_params: Default generation parameters
            cost_per_1k_tokens: Pricing information
            api_base: Custom API base URL (optional)
        """
        super().__init__(model_name, api_key, default_params, cost_per_1k_tokens)

        # Initialize Anthropic client
        client_kwargs = {"api_key": api_key}
        if api_base:
            client_kwargs["base_url"] = api_base

        self.client = Anthropic(**client_kwargs)

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> ModelResponse:
        """
        Generate a response using Anthropic's API.

        Args:
            prompt: Input prompt/question
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens in response
            **kwargs: Additional Anthropic-specific parameters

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
        else:
            # Anthropic requires max_tokens to be specified
            params['max_tokens'] = params.get('max_tokens', 2048)

        params.update(kwargs)

        try:
            # Make API call
            response = self.client.messages.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                **params
            )

            # Extract response data
            response_text = response.content[0].text
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens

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
                    'stop_reason': response.stop_reason,
                    'model': response.model,
                    'provider': 'anthropic'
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
                metadata={'provider': 'anthropic'},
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
