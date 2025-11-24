"""
HuggingFace Model Implementation

Provides integration with HuggingFace Inference API for Llama, Mistral, and other models
"""

import time
import logging
from typing import Dict, Any, Optional, List
import requests

from .base_model import BaseLLMModel, ModelResponse

logger = logging.getLogger(__name__)


class HuggingFaceModel(BaseLLMModel):
    """
    Implementation for HuggingFace Inference API.

    Supports: Llama 2, Llama 3, Mistral 7B, Mixtral 8x7B, and other HF models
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
        Initialize HuggingFace model client.

        Args:
            model_name: HuggingFace model identifier (e.g., 'meta-llama/Llama-2-70b-chat-hf')
            api_key: HuggingFace API token
            default_params: Default generation parameters
            cost_per_1k_tokens: Pricing information
            api_base: Custom API base URL
        """
        super().__init__(model_name, api_key, default_params, cost_per_1k_tokens)

        self.api_base = api_base or "https://api-inference.huggingface.co/models"
        self.api_url = f"{self.api_base}/{model_name}"
        self.headers = {"Authorization": f"Bearer {api_key}"}

    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate token count (rough approximation: 1 token ≈ 4 characters).

        Args:
            text: Input text

        Returns:
            Estimated token count
        """
        return len(text) // 4

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> ModelResponse:
        """
        Generate a response using HuggingFace Inference API.

        Args:
            prompt: Input prompt/question
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens in response
            **kwargs: Additional HuggingFace-specific parameters

        Returns:
            ModelResponse object
        """
        start_time = time.time()

        # Merge default params with call-specific params
        params = self.default_params.copy()
        if temperature is not None:
            params['temperature'] = temperature
        if max_tokens is not None:
            params['max_new_tokens'] = max_tokens
        params.update(kwargs)

        # Prepare request payload
        payload = {
            "inputs": prompt,
            "parameters": params,
            "options": {
                "wait_for_model": True,
                "use_cache": True
            }
        }

        try:
            # Make API call
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()

            # Parse response
            result = response.json()

            # Handle different response formats
            if isinstance(result, list) and len(result) > 0:
                response_text = result[0].get('generated_text', '')
            elif isinstance(result, dict):
                response_text = result.get('generated_text', result.get('text', ''))
            else:
                response_text = str(result)

            # Remove the original prompt from response if it's echoed back
            if response_text.startswith(prompt):
                response_text = response_text[len(prompt):].strip()

            # Estimate tokens (HuggingFace Inference API doesn't always return token counts)
            input_tokens = self._estimate_tokens(prompt)
            output_tokens = self._estimate_tokens(response_text)

            # Calculate cost (usually free for inference API, but track for consistency)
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
                    'provider': 'huggingface',
                    'model': self.model_name,
                    'tokens_estimated': True
                },
                error=None
            )

        except requests.exceptions.HTTPError as e:
            error_msg = f"HTTP Error: {e}"
            try:
                error_detail = response.json()
                error_msg = f"{error_msg} - {error_detail}"
            except:
                pass
            logger.error(f"Error generating response from {self.model_name}: {error_msg}")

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
                metadata={'provider': 'huggingface'},
                error=error_msg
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
                metadata={'provider': 'huggingface'},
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
