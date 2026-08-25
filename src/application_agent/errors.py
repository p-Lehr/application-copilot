class LLMProviderError(RuntimeError):
    """Base error for LLM provider failures."""


class ModelUnavailableError(LLMProviderError):
    """Raised when the configured model or provider is unavailable."""


class ModelTimeoutError(LLMProviderError):
    """Raised when a model request exceeds its timeout."""


class InvalidStructuredOutputError(LLMProviderError):
    """Raised when the model response cannot be validated."""

    def __init__(
        self,
        message: str,
        *,
        diagnostics: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.diagnostics = dict(diagnostics) if diagnostics is not None else None


class EmbeddingProviderError(RuntimeError):
    """Base error for embedding provider failures."""


class EmbeddingModelUnavailableError(EmbeddingProviderError):
    """Raised when the embedding model or provider is unavailable."""


class EmbeddingTimeoutError(EmbeddingProviderError):
    """Raised when an embedding request exceeds its timeout."""


class InvalidEmbeddingOutputError(EmbeddingProviderError):
    """Raised when an embedding response cannot be validated."""


class EvidenceMatchingValidationError(ValueError):
    """Raised when an evidence match violates deterministic domain rules."""


class FitScoringValidationError(ValueError):
    """Raised when requirements and matches cannot form a complete score."""


class AnalysisWorkflowError(RuntimeError):
    """Base error for controlled failures in the analysis workflow."""


class NoRequirementsExtractedError(AnalysisWorkflowError):
    """Raised when parsing produces no requirements to analyze."""


class RejectedClaimError(AnalysisWorkflowError):
    """Raised when deterministic claim validation rejects a match."""


class PersistenceError(RuntimeError):
    """Base error for controlled persistence failures."""


class DatabaseUnavailableError(PersistenceError):
    """Raised when the configured database cannot be reached."""


class ResourceNotFoundError(PersistenceError):
    """Raised when persistence references an unknown required resource."""
