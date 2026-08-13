from application_agent.domain.enums import VerificationStatus
from application_agent.prompts.evidence_matching import EVIDENCE_MATCHING_SYSTEM_PROMPT


def test_prompt_defines_all_match_statuses() -> None:
    for status in VerificationStatus:
        assert status.value in EVIDENCE_MATCHING_SYSTEM_PROMPT


def test_prompt_enforces_evidence_and_scope_boundaries() -> None:
    prompt = EVIDENCE_MATCHING_SYSTEM_PROMPT

    assert "ausschließlich evidence_id" in prompt
    assert "Erfinde keine Evidence-ID" in prompt
    assert "direkter und vollständiger Deckung" in prompt
    assert "nicht direkt dokumentiert" in prompt
    assert "keine Fit-Scores" in prompt
    assert "Bewerbungsempfehlungen" in prompt
