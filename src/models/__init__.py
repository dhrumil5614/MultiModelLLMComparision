"""
Model package initialization

Provides easy access to all model implementations and factory functions.
"""

from .base_model import BaseLLMModel, ModelResponse
from .openai_model import OpenAIModel
from .anthropic_model import AnthropicModel
from .huggingface_model import HuggingFaceModel

__all__ = [
    'BaseLLMModel',
    'ModelResponse',
    'OpenAIModel',
    'AnthropicModel',
    'HuggingFaceModel',
    'create_model',
    'create_models_from_config'
]


def create_model(
    provider: str,
    model_name: str,
    api_key: str,
    default_params: dict = None,
    cost_per_1k_tokens: dict = None,
    **kwargs
) -> BaseLLMModel:
    """
    Factory function to create a model instance based on provider.

    Args:
        provider: Provider name ('openai', 'anthropic', 'huggingface')
        model_name: Model identifier
        api_key: API key for authentication
        default_params: Default generation parameters
        cost_per_1k_tokens: Pricing information
        **kwargs: Additional provider-specific arguments

    Returns:
        Instance of appropriate model class

    Raises:
        ValueError: If provider is not supported
    """
    provider = provider.lower()

    if provider == 'openai':
        return OpenAIModel(
            model_name=model_name,
            api_key=api_key,
            default_params=default_params,
            cost_per_1k_tokens=cost_per_1k_tokens,
            **kwargs
        )
    elif provider == 'anthropic':
        return AnthropicModel(
            model_name=model_name,
            api_key=api_key,
            default_params=default_params,
            cost_per_1k_tokens=cost_per_1k_tokens,
            **kwargs
        )
    elif provider == 'huggingface':
        return HuggingFaceModel(
            model_name=model_name,
            api_key=api_key,
            default_params=default_params,
            cost_per_1k_tokens=cost_per_1k_tokens,
            **kwargs
        )
    else:
        raise ValueError(
            f"Unsupported provider: {provider}. "
            f"Supported providers: openai, anthropic, huggingface"
        )


def create_models_from_config(config: dict, api_keys: dict) -> dict:
    """
    Create multiple model instances from configuration.

    Args:
        config: Configuration dictionary from model_config.yaml
        api_keys: Dictionary of API keys {env_var_name: key_value}

    Returns:
        Dictionary of model instances {model_id: model_instance}

    Example:
        >>> config = yaml.safe_load(open('config/model_config.yaml'))
        >>> api_keys = {
        ...     'OPENAI_API_KEY': 'sk-...',
        ...     'ANTHROPIC_API_KEY': 'sk-ant-...',
        ...     'HUGGINGFACE_API_KEY': 'hf_...'
        ... }
        >>> models = create_models_from_config(config, api_keys)
        >>> response = models['gpt-4'].generate("Hello!")
    """
    models = {}

    for model_id, model_config in config.get('models', {}).items():
        provider = model_config['provider']
        model_name = model_config['model_name']
        api_key_env = model_config['api_key_env']

        # Get API key from provided keys
        api_key = api_keys.get(api_key_env)
        if not api_key:
            print(f"Warning: API key '{api_key_env}' not found for model '{model_id}'. Skipping.")
            continue

        # Create model instance
        try:
            models[model_id] = create_model(
                provider=provider,
                model_name=model_name,
                api_key=api_key,
                default_params=model_config.get('default_params'),
                cost_per_1k_tokens=model_config.get('cost_per_1k_tokens')
            )
        except Exception as e:
            print(f"Error creating model '{model_id}': {e}")

    return models
