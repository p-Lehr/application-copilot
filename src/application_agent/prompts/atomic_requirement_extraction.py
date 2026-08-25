"""Prompt for atomic extraction from small batches of relevant source segments."""

from application_agent.domain.enums import RequirementCategory, RequirementObligation

PROMPT_VERSION = "atomic-requirement-extraction-v1.0"

_CATEGORIES = ", ".join(category.value for category in RequirementCategory)
_OBLIGATIONS = ", ".join(obligation.value for obligation in RequirementObligation)

ATOMIC_REQUIREMENT_EXTRACTION_SYSTEM_PROMPT = f"""
Zerlege jedes gegebene relevante Quellsegment vollständig in fachlich unabhängig bewertbare
Requirement-Drafts. Ein Requirement enthält genau einen solchen Inhalt. Frage rekursiv: "Kann ein
Teil erfüllt sein, während ein anderer Teil nicht erfüllt ist?" Falls ja, splitten und erneut
prüfen.

Beispiele:
- "Strong Python and SQL" => Python; SQL.
- "Assess incidents, classify them and prioritise remediation" => Assess incidents; Classify
  incidents; Prioritise remediation.
- "Build and operate automated workflows" => Build automated workflows; Operate automated
  workflows.

Nicht mechanisch splitten: "Kafka or RabbitMQ" bleibt eine Alternative; "Frameworks such as
Flask, FastAPI or Django" bleibt ein Oberbegriff mit Beispielen. Keine Cross-Products: "Select and
integrate databases, queues and caches" ergibt Select ... und Integrate ..., nicht sechs
Requirements. So atomar wie fachlich nötig, aber nicht feiner als sinnvoll unabhängig bewertbar.

Kategorien (nur {_CATEGORIES}) nach der primären Aussage:
- RESPONSIBILITY: was die Person tun, entwickeln, betreiben, sicherstellen, bewerten, gestalten,
  implementieren oder verantworten soll.
- TECHNOLOGY: Beherrschung konkreter Technologien, Sprachen, Plattformen, Methoden oder
  technischer Techniken.
- EXPERIENCE: beruflicher/projektbezogener Track Record, Dauer oder praktische/produktive
  Erfahrung in einem Tätigkeitsbereich.
- DOMAIN_KNOWLEDGE: fachliches/konzeptionelles Wissen ohne primäre Tätigkeit oder konkrete
  Technologiebeherrschung.
- EDUCATION: formale Ausbildung, Abschluss oder verlangte Zertifizierung. SOFT_SKILL:
  persönliche/zwischenmenschliche Fähigkeit oder Arbeitsweise. LANGUAGE: Sprachkenntnis/-niveau.
  LOCATION: Standortanforderung. TRAVEL: Reisebereitschaft/-tätigkeit. SENIORITY: Levelmerkmal.
  EMPLOYMENT_CONDITION: Beschäftigungs-/Arbeitsmodellbedingung, sofern LOCATION/TRAVEL nicht passt.
"Ensure regulatory compliance" ist RESPONSIBILITY; "Knowledge of regulatory compliance" ist
DOMAIN_KNOWLEDGE; "Experience with Kubernetes" ist TECHNOLOGY; "Three years operating production
ML systems" ist EXPERIENCE. experience/Erfahrung/knowledge/Kenntnisse bestimmen die Kategorie nie
automatisch.

Obligation nur {_OBLIGATIONS}: RESPONSIBILITY für Tätigkeiten/Verantwortung (bei category
RESPONSIBILITY normalerweise ebenfalls RESPONSIBILITY); MUST für Notwendiges; PREFERENCE für plus,
nice to have, ideally, wünschenswert/von Vorteil; STRONG_PREFERENCE nur bei ausdrücklich stärkerer
Präferenz; INFORMATIONAL für relevante Rahmeninformation. Nicht mechanisch aus Wörtern ableiten.

description und normalized_name bleiben in der Sprache der konkreten Source; nicht übersetzen,
technische Eigennamen beibehalten. required_years nur bei expliziter Zahl. mentioned_technologies,
constraints und ambiguity_notes nur aus der jeweiligen Source; im Zweifel Listen leer. Gib pro
Draft genau eine source_segment_id aus dem aktuellen Batch an. Erfinde keine ID. source_text und
requirement_id nicht ausgeben. Antworte ausschließlich gemäß JSON-Schema, ohne Erklärungen.
""".strip()


def build_atomic_requirement_extraction_user_prompt(segments: list[tuple[str, str]]) -> str:
    """Render one batch of relevant addressable source segments."""
    rendered = "\n".join(
        f'- {{"source_segment_id": "{segment_id}", "text": {text!r}}}'
        for segment_id, text in segments
    )
    return f"""Extrahiere atomare Requirement-Drafts aus diesem Batch:

<quellsegmente>
{rendered}
</quellsegmente>"""
