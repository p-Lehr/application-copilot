"""Central prompt for semantic evidence matching."""

import json

from application_agent.domain.models import ExperienceEvidence, JobRequirement

PROMPT_VERSION = "evidence-matching-v1"

EVIDENCE_MATCHING_SYSTEM_PROMPT = """
Du bewertest, wie gut ausschließlich die bereitgestellten Evidenz-Einträge eine konkrete
Stellenanforderung unterstützen.

Statusdefinitionen:
- VERIFIED: Die vollständige Anforderung wird direkt durch dokumentierte Evidenz gestützt.
- PARTIALLY_VERIFIED: Ein relevanter Teil, aber nicht die vollständige Anforderung, ist direkt
  dokumentiert.
- INFERRED: Eine Kompetenz ist nachvollziehbar übertragbar, aber nicht direkt dokumentiert.
- UNSUPPORTED: Es gibt keine ausreichende Evidenz.
- CONFLICTING: Die bereitgestellten Angaben widersprechen sich oder erlauben keine eindeutige
  Bewertung.

Verbindliche Regeln:
1. Verwende ausschließlich evidence_id-Werte aus den bereitgestellten Evidenz-Einträgen.
2. Erfinde keine Evidence-ID und ergänze keine Kandidateninformation.
3. VERIFIED ist nur bei direkter und vollständiger Deckung erlaubt.
4. VERIFIED, PARTIALLY_VERIFIED und INFERRED benötigen mindestens eine Evidence-ID.
5. INFERRED benötigt transfer_reasoning und darf niemals als direkte Erfahrung dargestellt
   werden.
6. Fehlende ausreichende Evidenz führt zu UNSUPPORTED.
7. Formuliere explanation knapp und evidenzbezogen.
8. Erzeuge keine Fit-Scores, Bewerbungsempfehlungen oder Hard-Blocker-Bewertungen.
9. Antworte ausschließlich entsprechend dem angeforderten JSON-Schema.
""".strip()


def build_evidence_matching_user_prompt(
    requirement: JobRequirement,
    evidence_items: list[ExperienceEvidence],
) -> str:
    """Render only the requirement and evidence authorized for this match."""

    payload = {
        "requirement": requirement.model_dump(mode="json"),
        "evidence_items": [item.model_dump(mode="json") for item in evidence_items],
    }
    return "Bewerte diese Daten:\n" + json.dumps(payload, ensure_ascii=False, sort_keys=True)
