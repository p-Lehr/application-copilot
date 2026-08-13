class LLMProviderError(RuntimeError):
    """Base error for LLM provider failures."""


class ModelUnavailableError(LLMProviderError):
    """Raised when the configured model or provider is unavailable."""


class ModelTimeoutError(LLMProviderError):
    """Raised when a model request exceeds its timeout."""


class InvalidStructuredOutputError(LLMProviderError):
    """Raised when the model response cannot be validated."""


class EvidenceMatchingValidationError(ValueError):
    """Raised when an evidence match violates deterministic domain rules."""


class FitScoringValidationError(ValueError):
    """Raised when requirements and matches cannot form a complete score."""
