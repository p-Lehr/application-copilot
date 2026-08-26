"""Deterministic keyword-based evidence retrieval baseline."""

from application_agent.adapters.retrieval.limits import validate_top_k
from application_agent.domain.models import (
    CandidateProfile,
    EvidenceCandidate,
    ExperienceEvidence,
    JobRequirement,
)
from application_agent.retrieval.text import (
    aliases_in_text,
    extract_keywords,
    join_non_empty,
    normalize_text,
)


class KeywordEvidenceRetriever:
    """Rank evidence candidates using only deterministic profile data."""

    def retrieve(
        self,
        requirement: JobRequirement,
        profile: CandidateProfile,
        top_k: int = 5,
    ) -> list[EvidenceCandidate]:
        validate_top_k(top_k)

        requirement_terms = {
            normalize_text(term)
            for term in [requirement.normalized_name, *requirement.mentioned_technologies]
        }
        requirement_text = join_non_empty(
            [
                requirement.normalized_name,
                requirement.description,
                *requirement.mentioned_technologies,
            ]
        )
        requirement_aliases = aliases_in_text(requirement_text)
        keywords = extract_keywords(requirement.description, requirement.normalized_name)

        skill_links: dict[str, set[str]] = {}
        for skill in profile.skills:
            skill_term = normalize_text(skill.normalized_name)
            skill_aliases = aliases_in_text(join_non_empty([skill.name, skill.normalized_name]))
            matches_requirement = skill_term in requirement_terms or bool(
                requirement_aliases.keys() & skill_aliases.keys()
            )
            if matches_requirement:
                for evidence_id in skill.evidence_ids:
                    skill_links.setdefault(evidence_id, set()).add(skill.normalized_name)

        candidates: dict[str, EvidenceCandidate] = {}
        for evidence in profile.evidence_items:
            candidate = self._score_evidence(
                evidence,
                requirement_terms=requirement_terms,
                requirement_aliases=requirement_aliases,
                keywords=keywords,
                linked_skills=skill_links.get(evidence.evidence_id, set()),
            )
            if candidate.score > 0:
                candidates[evidence.evidence_id] = candidate

        ranked = sorted(candidates.values(), key=lambda item: (-item.score, item.evidence_id))
        return ranked[:top_k]

    @staticmethod
    def _score_evidence(
        evidence: ExperienceEvidence,
        *,
        requirement_terms: set[str],
        requirement_aliases: dict[str, frozenset[str]],
        keywords: frozenset[str],
        linked_skills: set[str],
    ) -> EvidenceCandidate:
        score = 0
        reasons: list[str] = []
        evidence_technologies = {normalize_text(value) for value in evidence.technologies}
        exact_technologies = sorted(requirement_terms & evidence_technologies)
        if exact_technologies:
            score += 5
            reasons.append(f"exact technology overlap (+5): {', '.join(exact_technologies)}")

        if linked_skills:
            score += 4
            reasons.append(f"linked matching skill (+4): {', '.join(sorted(linked_skills))}")

        evidence_text = join_non_empty(
            [
                evidence.claim,
                evidence.context,
                evidence.project,
                *evidence.technologies,
                *evidence.responsibilities,
            ]
        )
        evidence_aliases = aliases_in_text(evidence_text)
        alias_hits: list[str] = []
        for canonical in sorted(requirement_aliases.keys() & evidence_aliases.keys()):
            if requirement_aliases[canonical] != evidence_aliases[canonical]:
                alias_hits.append(canonical)
        if alias_hits:
            score += 3
            reasons.append(f"synonym/alias match (+3): {', '.join(alias_hits)}")

        evidence_keywords = extract_keywords(evidence_text)
        keyword_hits = sorted(keywords & evidence_keywords)[:3]
        if keyword_hits:
            score += len(keyword_hits)
            reasons.append(f"keyword matches (+{len(keyword_hits)}): {', '.join(keyword_hits)}")

        return EvidenceCandidate(evidence_id=evidence.evidence_id, score=score, reasons=reasons)
