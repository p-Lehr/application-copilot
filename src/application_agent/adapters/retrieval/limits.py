"""Shared bounds for retrieval result counts."""

MAX_RETRIEVAL_TOP_K = 10


def validate_top_k(top_k: int) -> None:
    if not 1 <= top_k <= MAX_RETRIEVAL_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_RETRIEVAL_TOP_K}")
