from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from application_agent.observability import (
    AnalysisObservation,
    analysis_observation_scope,
    record_embedding_call,
    record_model_call,
    record_retry,
)


def _parallel_observation(
    barrier: Barrier, model_calls: int, embedding_calls: int, retries: int
) -> AnalysisObservation:
    with analysis_observation_scope() as observation:
        for _ in range(model_calls):
            record_model_call()
        for _ in range(embedding_calls):
            record_embedding_call()
        for _ in range(retries):
            record_retry()
        barrier.wait()
        return AnalysisObservation(
            model_call_count=observation.model_call_count,
            embedding_call_count=observation.embedding_call_count,
            retry_count=observation.retry_count,
        )


def test_analysis_observation_counters_are_isolated_and_cleaned_up() -> None:
    barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_parallel_observation, barrier, 2, 1, 3)
        second = pool.submit(_parallel_observation, barrier, 5, 4, 1)

    assert first.result() == AnalysisObservation(2, 1, 3)
    assert second.result() == AnalysisObservation(5, 4, 1)

    with analysis_observation_scope() as fresh:
        assert fresh == AnalysisObservation()
