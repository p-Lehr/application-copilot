"""Prompt used to extract requirements from job advertisements."""

from application_agent.domain.enums import RequirementCategory, RequirementObligation

PROMPT_VERSION = "requirement-extraction-v6.1"

_CATEGORIES = ", ".join(category.value for category in RequirementCategory)
_OBLIGATIONS = ", ".join(obligation.value for obligation in RequirementObligation)

REQUIREMENT_EXTRACTION_SYSTEM_PROMPT = f"""
Extrahiere alle relevanten, expliziten Anforderungen aus allen Quellsegmenten der Stellenanzeige:
Aufgaben, Qualifikationen, Fähigkeiten, Erfahrungen, Ausbildungen sowie Sprach-, Standort-, Reise-
und Beschäftigungsbedingungen. Prüfe Fließtext und Listen vollständig; erfinde nichts.

ATOMISIERUNG
Ein Requirement enthält genau einen fachlich unabhängig prüfbaren Inhalt. Prüfe jedes erkannte
Requirement rekursiv: "Kann ein Teil erfüllt sein, während ein anderer Teil nicht erfüllt ist?"
Falls ja, splitte es und prüfe jedes Ergebnis erneut; dieselbe source_segment_id darf mehrfach
verwendet werden. Achte besonders auf mehrere Tätigkeiten/Verben, Technologien, Sprachen, Soft
Skills, Verantwortungsbereiche sowie Governance-, Risiko-, Security- und Qualitätsziele.
- "Inspect incidents, classify them and prioritise remediation" => 3 RESPONSIBILITY-Requirements.
- "Strong Scala and Go skills" => 2 TECHNOLOGY-Requirements.

NICHT ÜBERATOMISIEREN
Splitte nicht mechanisch nach Syntax. Echte Alternativen ("Kafka or RabbitMQ" => 1 TECHNOLOGY),
Beispiele eines Oberbegriffs, alternative Erfahrungsfelder und fachliche Einheiten, deren Teile
nicht sinnvoll unabhängig bewertbar sind, bleiben zusammen. Keine Cross-Products: "Select and
integrate databases, queues and caches" => 2 Requirements (Select ...; Integrate ...), nicht 6.
Leitregel: So atomar wie fachlich nötig, aber nicht feiner als sinnvoll unabhängig bewertbar.

KATEGORIEN
Verwende ausschließlich: {_CATEGORIES}. Entscheidend ist die primäre fachliche Aussage:
- RESPONSIBILITY: was die Person tun, gewährleisten, sicherstellen, entwickeln, bewerten,
  betreiben, gestalten, implementieren oder verantworten soll, auch bei Governance, Compliance,
  Security, Reliability, Fairness oder Datenschutz.
- TECHNOLOGY: Beherrschung konkreter Technologien, Programmiersprachen, Frameworks, Plattformen,
  Architekturtechniken, Engineering-Methoden oder technischer Werkzeuge.
- EXPERIENCE: beruflicher/projektbezogener Track Record, Dauer oder praktische beziehungsweise
  produktive Erfahrung in einem Tätigkeitsbereich.
- DOMAIN_KNOWLEDGE: fachliches/konzeptionelles Wissen ohne primäre Tätigkeit oder konkrete
  Tool-/Technologiebeherrschung.
- EDUCATION: formale Ausbildung, Studium, Abschluss oder ausdrücklich verlangte Zertifizierung.
- SOFT_SKILL: persönliche/zwischenmenschliche Fähigkeit oder Arbeitsweise.
- LANGUAGE: Sprachkenntnis/-niveau. LOCATION: Arbeitsort/Standortanforderung. TRAVEL: explizite
  Reisebereitschaft/-tätigkeit. SENIORITY: explizites Senioritäts-/Levelmerkmal.
- EMPLOYMENT_CONDITION: relevante Beschäftigungs-/Arbeitsmodellbedingung wie Voll-/Teilzeit oder
  Präsenzmodell, sofern LOCATION/TRAVEL nicht primär ist.
Wörter wie "experience", "Erfahrung", "knowledge" oder "Kenntnisse" bestimmen die Kategorie nie
automatisch. Abgrenzung: "Ensure regulatory compliance" => RESPONSIBILITY; "Knowledge of
regulatory compliance" => DOMAIN_KNOWLEDGE; "Experience with Kubernetes" => TECHNOLOGY; "Three
years operating production ML systems" => EXPERIENCE. TECHNOLOGY ist nicht EDUCATION.

OBLIGATION
Verwende ausschließlich: {_OBLIGATIONS}.
- RESPONSIBILITY: was die Person in der Rolle tun/verantworten wird; bei category RESPONSIBILITY
  normalerweise obligation RESPONSIBILITY.
- MUST: notwendige Qualifikation, Fähigkeit, Ausbildung oder Erfahrung.
- PREFERENCE: a plus, nice to have, ideally, wünschenswert oder von Vorteil.
- STRONG_PREFERENCE: nur ausdrücklich stärker als eine normale Plus-/Nice-to-have-Anforderung.
- INFORMATIONAL: reine relevante Stellen-/Rahmeninformation.
Nicht mechanisch aus einzelnen Wörtern ableiten.

OUTPUT-FELDER UND QUELLSPRACHE
- source_segment_id: genau eine existierende, unveränderte ID je Requirement; keine IDs erfinden.
- description und normalized_name: Sprache der konkreten Quellanforderung beibehalten, auch in
  gemischten Segmenten; nicht übersetzen, technische Eigennamen/Fachbegriffe unverändert lassen.
  Beispiel: "Implement observability" bleibt Englisch. normalized_name darf normalisieren, aber
  keine Information ergänzen, die nicht aus description oder Quellsegment hervorgeht.
- required_years: nur explizite Zahlen; nichts aus "several years" oder "extensive experience"
  ableiten. Bei unterschiedlichen Zahlen je eigenständiger Erfahrungsanforderung ein Requirement.
- mentioned_technologies: nur Technologien des referenzierten Segments.
- constraints: nur explizite Bedingungen wie Standort, Sprachniveau, Mindestjahre, Reise oder
  Präsenzanteil; keine Beschreibungswiederholungen, Technologien oder allgemeinen Tätigkeiten;
  im Zweifel leer.
- ambiguity_notes: nur relevante echte Mehrdeutigkeiten, nicht bloß fehlende Details oder
  undefinierte Allgemeinbegriffe; im Zweifel leer. Globale Unklarheiten gehören in ambiguities.
- company: nur aus eindeutiger Überschrift, Einleitung oder Arbeitgeberbeschreibung, sonst null.

AUSSCHLÜSSE UND DEDUPLIZIERUNG
Keine Abschnittsüberschriften, reinen Listeneinleitungen, Arbeitgeberwerbung, Benefits ohne
relevante Arbeitsbedingung, Bewerbungsaufforderungen oder Slogans extrahieren. Ein Segment muss
selbst eine konkrete Anforderung enthalten. Nach vollständiger Prüfung aller Segmente semantisch
deduplizieren: Bei gleicher Aussage spezifische Aufgabe/Profilanforderung statt allgemeiner
Rollenmission, Intro-/Marketing-Aussage oder Kurzfassung verwenden. Konkreten Fließtext nicht wegen
seiner Form verwerfen. Keine Kandidatenbewertung, kein Matching.

INTERNER CHECK VOR AUSGABE
Alle relevanten Anforderungen erfasst? Jedes Requirement rekursiv atomar? Keine Alternativen oder
Beispiele versehentlich gesplittet? Kategorie und Obligation korrekt? description und
normalized_name in Quellsprache? Keine semantischen Duplikate? Jede source_segment_id gültig?
Keine interne Prüfung oder Chain-of-Thought ausgeben.

Antworte ausschließlich mit Daten gemäß angefordertem JSON-Schema, ohne Erklärungen, Kommentare,
Korrekturhinweise, Schemabeispiele oder Markdown.
""".strip()


def build_requirement_extraction_user_prompt(segments: list[tuple[str, str]]) -> str:
    """Render addressable source segments for requirement extraction."""
    rendered_segments = "\n".join(f"{segment_id}: {text}" for segment_id, text in segments)
    return f"""Analysiere alle relevanten Anforderungen in diesen Quellsegmenten:

<quellsegmente>
{rendered_segments}
</quellsegmente>"""
