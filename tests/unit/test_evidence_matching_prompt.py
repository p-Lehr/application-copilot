from application_agent.domain.enums import VerificationStatus
from application_agent.prompts.evidence_matching import EVIDENCE_MATCHING_SYSTEM_PROMPT


def test_prompt_defines_all_match_statuses() -> None:
    for status in VerificationStatus:
        assert status.value in EVIDENCE_MATCHING_SYSTEM_PROMPT


def test_prompt_enforces_candidate_reference_and_scope_boundaries() -> None:
    prompt = EVIDENCE_MATCHING_SYSTEM_PROMPT

    assert "ausschließlich candidate_reference" in prompt
    assert "Erfinde keine Candidate-Referenz" in prompt
    assert "ALLE wesentlichen Bestandteile direkt belegt" in prompt
    assert "nicht direkt dokumentiert" in prompt
    assert "keine Fit-Scores" in prompt
    assert "Bewerbungsempfehlungen" in prompt


def test_prompt_forbids_verified_when_only_some_technologies_are_supported() -> None:
    prompt = EVIDENCE_MATCHING_SYSTEM_PROMPT

    assert "mehrere explizit genannte Technologien" in prompt
    assert '"Experience with AWS, Azure and Kubernetes"' in prompt
    assert "PARTIALLY_VERIFIED, nicht VERIFIED" in prompt


def test_prompt_forbids_verified_for_unsupported_context_component() -> None:
    prompt = EVIDENCE_MATCHING_SYSTEM_PROMPT

    assert "Fähigkeit plus Einsatzkontext" in prompt
    assert "Ein starker direkter Treffer für nur einen Teil" in prompt
    assert "die gesamte Anforderung" in prompt


def test_prompt_allows_unsupported_for_merely_similar_retrieval_candidates() -> None:
    prompt = EVIDENCE_MATCHING_SYSTEM_PROMPT

    assert "Retrieval liefert nur mögliche Kandidaten" in prompt
    assert "Bloße Wortähnlichkeit" in prompt
    assert "verwende UNSUPPORTED" in prompt


def test_prompt_keeps_verified_for_fully_supported_composite_requirement() -> None:
    assert (
        "vollständig zusammengesetzte Anforderung darf VERIFIED bleiben"
        in EVIDENCE_MATCHING_SYSTEM_PROMPT
    )


def test_prompt_keeps_local_candidate_reference_provenance() -> None:
    prompt = EVIDENCE_MATCHING_SYSTEM_PROMPT

    assert "candidate_reference-Werte" in prompt
    assert "Evidence-ID" not in prompt
