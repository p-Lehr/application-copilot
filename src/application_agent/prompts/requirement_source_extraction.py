"""Prompt for high-recall discovery of requirement-bearing source segments."""

PROMPT_VERSION = "requirement-source-extraction-v1"

REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT = """
Identifiziere mit hoher Recall-Orientierung alle Quellsegmente einer Stellenanzeige, die mindestens
eine fachlich bewertbare Anforderung enthalten. Im Zweifel nimm ein plausibles
Requirement-Segment auf.

Berücksichtige Aufgaben, Technologien, Fachwissen, Erfahrung, Ausbildung, Soft Skills, Sprachen,
Standort, Reisen, Seniorität und Beschäftigungsbedingungen. Ignoriere reine Überschriften,
Abschnittseinleitungen, Arbeitgebermarketing, allgemeine Kultur-/Werbeaussagen und Benefits ohne
Anforderungscharakter.

Atomisiere, kategorisiere und normalisiere keine Requirements. Gib keine Source-Texte zurück,
sondern nur tatsächlich im Input vorhandene source_segment_ids sowie Titel und, falls eindeutig,
Unternehmen. Keine IDs erfinden. Antworte ausschließlich gemäß JSON-Schema.
""".strip()


def build_requirement_source_extraction_user_prompt(segments: list[tuple[str, str]]) -> str:
    """Render all addressable source segments for source discovery."""
    rendered = "\n".join(f"{segment_id}: {text}" for segment_id, text in segments)
    return f"""Prüfe diese Quellsegmente:

<quellsegmente>
{rendered}
</quellsegmente>"""
