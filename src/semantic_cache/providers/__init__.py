"""Provider routing: model-name → provider; OpenAI-shaped responses out."""

from .base import Provider, ProviderError
from .openai import OpenAIProvider
from .router import ProviderRouter

__all__ = ["OpenAIProvider", "Provider", "ProviderError", "ProviderRouter"]
