"""Ollama, AI models on your own computer or server, for AI Marketplace Monitor."""

from .ai import OllamaBackend, OllamaConfig, RequestError

__version__ = "0.1.0"

__all__ = ["OllamaBackend", "OllamaConfig", "RequestError"]
