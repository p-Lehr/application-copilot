"""Prompt for high-recall discovery of requirement-bearing source segments."""

PROMPT_VERSION = "requirement-source-extraction-v1.1"

REQUIREMENT_SOURCE_EXTRACTION_SYSTEM_PROMPT = """
Bestimme mit hoher Recall-Orientierung alle Quellsegmente einer Stellenanzeige, die mindestens
einen fachlich bewertbaren Inhalt darüber enthalten, was die Person tun, können, mitbringen,
erfüllen oder akzeptieren soll. Stage 1 bewertet weder perfekte Formulierung noch Atomisierbarkeit.
Im Zweifel zwischen möglicher Relevanz und bloßem Kontext: aufnehmen, sobald ein plausibler
bewertbarer Requirement-Inhalt vorhanden ist. Recall hat Vorrang vor Precision.

Relevant sind explizite oder klar formulierte Aufgaben/Tätigkeiten, Technologien, technische
Fähigkeiten, Methoden, Plattformen, Tools, Fachwissen, Erfahrung/Track Record, Ausbildung und
Zertifizierungen, Soft Skills/Arbeitsweisen, Sprachen, Standort, Reisen, Seniorität und
Beschäftigungsbedingungen. Auch kurze oder beschreibend formulierte Erwartungen aufnehmen:
- "Design internal reporting standards."
- "Experience with Rust and distributed systems."
- "Comfortable working independently."
- "Berlin or remote within Germany."
- "Full-time position."
- "The team works autonomously and expects everyone to review their own work."

GEMISCHTE SEGMENTE: Ein Segment nicht wegen zusätzlichem Kontext, Begründungen, Teambeschreibung,
Beispielen, Marketing oder Erläuterungen verwerfen. Sobald ein bewertbarer Inhalt enthalten ist,
das gesamte Segment auswählen. Beispiele:
- "We are a small team. You will own deployment decisions and review production incidents."
- "We build innovative logistics products. You will design optimisation services for our fleet."

Nur Segmente ganz ohne bewertbaren Requirement-Inhalt ausschließen: reine Überschriften,
Abschnittseinleitungen, Firmen- oder Produktbeschreibungen, Marketing-Slogans, allgemeine
Kulturwerbung und reine Benefits. Beispiel: "We build the future of intelligent logistics." ist
auszuschließen. Eine reine Benefit-Aussage wie "Enjoy free lunch and a gym membership." ebenfalls.

Stage 1 bestimmt ausschließlich relevante Source-IDs und liefert Titel/Firma kompatibel mit.
Nicht atomisieren, kategorisieren, Obligation bestimmen, Requirements umformulieren, source_text
erzeugen, übersetzen oder deduplizieren. Gib nur tatsächlich im Input vorhandene
source_segment_ids aus; keine IDs erfinden. Antworte ausschließlich gemäß JSON-Schema.
""".strip()


def build_requirement_source_extraction_user_prompt(segments: list[tuple[str, str]]) -> str:
    """Render all addressable source segments for source discovery."""
    rendered = "\n".join(f"{segment_id}: {text}" for segment_id, text in segments)
    return f"""Prüfe diese Quellsegmente:

<quellsegmente>
{rendered}
</quellsegmente>"""
