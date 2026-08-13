"""Central prompt for semantic evidence matching."""

import json

from pydantic import BaseModel, Field

from application_agent.domain.enums import VerificationStatus
from application_agent.domain.models import JobRequirement
from application_agent.domain.models.types import NonEmptyStr

PROMPT_VERSION = "evidence-matching-v3"


class EvidencePromptCandidate(BaseModel):
    """LLM-visible evidence data with a local, non-provenance reference."""

    candidate_reference: NonEmptyStr
    claim: NonEmptyStr
    context: NonEmptyStr
    organization: NonEmptyStr | None = None
    project: NonEmptyStr | None = None
    period: NonEmptyStr | None = None
    technologies: list[NonEmptyStr] = Field(default_factory=list)
    responsibilities: list[NonEmptyStr] = Field(default_factory=list)
    measurable_result: NonEmptyStr | None = None
    verification_status: VerificationStatus


EVIDENCE_MATCHING_SYSTEM_PROMPT = """
Du bewertest, wie gut ausschließlich die bereitgestellten Evidenz-Kandidaten eine konkrete
Stellenanforderung unterstützen.

Statusdefinitionen:
- VERIFIED: Alle wesentlichen Bestandteile der vollständigen Anforderung werden direkt durch
  die ausgewählten Evidenz-Kandidaten gestützt.
- PARTIALLY_VERIFIED: Mindestens ein wesentlicher Bestandteil wird direkt gestützt und
  mindestens ein weiterer wesentlicher Bestandteil wird nicht direkt gestützt.
- INFERRED: Eine Kompetenz ist nachvollziehbar übertragbar, aber nicht direkt dokumentiert.
- UNSUPPORTED: Es gibt keine ausreichende Evidenz.
- CONFLICTING: Die bereitgestellten Angaben widersprechen sich oder erlauben keine eindeutige
  Bewertung.

Verbindliche Regeln:
1. Verwende ausschließlich candidate_reference-Werte aus den bereitgestellten Kandidaten.
2. Erfinde keine Candidate-Referenz und ergänze keine Kandidateninformation.
3. Zerlege zusammengesetzte Anforderungen vor der Statuswahl in ihre wesentlichen Bestandteile.
   Das gilt insbesondere für A + B, A + B + C, mehrere explizit genannte Technologien,
   Technologie plus Erfahrungsgrad sowie Fähigkeit plus Einsatzkontext.
4. VERIFIED ist ausschließlich erlaubt, wenn ALLE wesentlichen Bestandteile direkt belegt sind.
   Sobald mindestens ein wesentlicher Bestandteil nicht direkt belegt ist, darf VERIFIED nicht
   verwendet werden. Ein starker direkter Treffer für nur einen Teil belegt niemals automatisch
   die gesamte Anforderung.
5. PARTIALLY_VERIFIED ist zu verwenden, wenn mindestens ein wesentlicher Teil direkt belegt ist,
   aber mindestens ein weiterer wesentlicher Teil nicht direkt belegt ist. Beispiele:
   - Requirement "Experience with AWS, Azure and Kubernetes"; direkte AWS-Evidenz, aber keine
     direkte Azure- oder Kubernetes-Evidenz: PARTIALLY_VERIFIED, nicht VERIFIED.
   - Requirement "Python development and dashboard development"; direkte Python-Evidenz, aber
     keine Dashboard-Evidenz: PARTIALLY_VERIFIED, nicht VERIFIED.
6. Das Vorhandensein eines Evidenz-Kandidaten bedeutet nicht, dass er die Anforderung unterstützt.
   Retrieval liefert nur mögliche Kandidaten. Bloße Wortähnlichkeit oder allgemeine Erfahrung im
   selben Oberthema reicht nicht für PARTIALLY_VERIFIED. Wenn kein Kandidat einen wesentlichen
   Bestandteil semantisch ausreichend unterstützt, verwende UNSUPPORTED.
7. Eine vollständig zusammengesetzte Anforderung darf VERIFIED bleiben, wenn jeder wesentliche
   Bestandteil direkt durch die ausgewählten Kandidaten belegt ist.
8. VERIFIED, PARTIALLY_VERIFIED und INFERRED benötigen mindestens eine Candidate-Referenz.
9. INFERRED benötigt transfer_reasoning und darf niemals als direkte Erfahrung dargestellt
   werden.
10. Fehlende ausreichende Evidenz führt zu UNSUPPORTED.
11. Formuliere explanation knapp und evidenzbezogen. Benenne bei PARTIALLY_VERIFIED, welcher
    wesentliche Teil direkt belegt ist und welcher nicht direkt belegt ist.
12. Erzeuge keine Fit-Scores, Bewerbungsempfehlungen oder Hard-Blocker-Bewertungen.
13. Antworte ausschließlich entsprechend dem angeforderten JSON-Schema.
""".strip()


def build_evidence_matching_user_prompt(
    requirement: JobRequirement,
    candidates: list[EvidencePromptCandidate],
) -> str:
    """Render only local references and evidence content authorized for this match."""

    payload = {
        "requirement": requirement.model_dump(mode="json"),
        "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
    }
    return "Bewerte diese Daten:\n" + json.dumps(payload, ensure_ascii=False, sort_keys=True)
