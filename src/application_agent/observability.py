"""Central structured logging configuration and correlation context."""

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, cast

import structlog


@dataclass(slots=True)
class AnalysisObservation:
    model_call_count: int = 0
    embedding_call_count: int = 0
    retry_count: int = 0


_analysis_observation: ContextVar[AnalysisObservation | None] = ContextVar(
    "analysis_observation", default=None
)


def configure_logging(*, level: str = "INFO", console: bool = False) -> None:
    """Configure structlog and the standard-library logging backend."""
    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        timestamper,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    renderer: structlog.types.Processor = (
        structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())
        if console
        else structlog.processors.JSONRenderer()
    )
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return cast(structlog.stdlib.BoundLogger, structlog.get_logger(name))


def bind_context(**values: Any) -> None:
    structlog.contextvars.bind_contextvars(**values)


def clear_context() -> None:
    structlog.contextvars.clear_contextvars()


@contextmanager
def analysis_observation_scope() -> Iterator[AnalysisObservation]:
    """Create isolated technical counters for one logical analysis."""
    observation = AnalysisObservation()
    token = _analysis_observation.set(observation)
    try:
        yield observation
    finally:
        _analysis_observation.reset(token)


def record_model_call() -> None:
    observation = _analysis_observation.get()
    if observation is not None:
        observation.model_call_count += 1


def record_embedding_call() -> None:
    observation = _analysis_observation.get()
    if observation is not None:
        observation.embedding_call_count += 1


def record_retry() -> None:
    observation = _analysis_observation.get()
    if observation is not None:
        observation.retry_count += 1


@contextmanager
def bound_context(**values: Any) -> Iterator[None]:
    """Temporarily bind values while restoring any prior context afterwards."""
    tokens = structlog.contextvars.bind_contextvars(**values)
    try:
        yield
    finally:
        structlog.contextvars.reset_contextvars(**tokens)
