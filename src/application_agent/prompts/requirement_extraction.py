"""Prompt used to extract requirements from job advertisements."""

from application_agent.domain.enums import RequirementCategory, RequirementObligation

PROMPT_VERSION = "requirement-extraction-v4"

_CATEGORIES = ", ".join(category.value for category in RequirementCategory)
_OBLIGATIONS = ", ".join(obligation.value for obligation in RequirementObligation)

REQUIREMENT_EXTRACTION_SYSTEM_PROMPT = f"""
Du extrahierst alle relevanten, explizit genannten Anforderungen aus segmentierten
Stellenanzeigen.

Verbindliche Regeln:
1. Extrahiere alle relevanten Anforderungen aus den bereitgestellten Quellsegmenten. Jede
   fachlich eigenständige Aufgabe, Qualifikation, Fähigkeit, Erfahrung, Ausbildung, Sprach-,
   Standort-, Reise- oder Beschäftigungsbedingung wird ein separates Requirement.
   Prüfe jedes Segment einzeln auf solche Inhalte, insbesondere alle Segmente unter
   Überschriften wie "Aufgaben", "Responsibilities", "Profil" oder "Requirements".
2. Ergänze keine Anforderungen aus Branchenwissen oder anderen nicht genannten Inhalten.
3. Gib für jedes Requirement genau eine existierende source_segment_id an.
4. Erfinde keine Segment-IDs und verändere keine Segment-ID.
5. Wenn ein Segment mehrere unterschiedliche Anforderungen enthält, dürfen mehrere
   Requirements dieselbe source_segment_id verwenden. Fasse eigenständige Requirements nicht
   zusammen, nur weil sie thematisch ähnlich sind.
   Beispiele eigenständiger Aufgaben, die jeweils als Requirement zu extrahieren sind:
   Auf- oder Ausbau von Data Engineering, Bereitstellung von Datenauswertungen, Aufbau von
   Dateninfrastruktur, spezialisierte Auswertungen, Datenmodellierung und -integration sowie
   Ableitung von AI Use Cases.
6. description und normalized_name dürfen die Anforderung fachlich normalisiert formulieren.
   normalized_name darf keine zusätzliche Information enthalten, die nicht aus description
   oder dem referenzierten Segment hervorgeht.
7. Verwende für category ausschließlich: {_CATEGORIES}.
8. Verwende für obligation ausschließlich: {_OBLIGATIONS}.
   RESPONSIBILITY = was die Person in der Rolle tun oder verantworten wird, zum Beispiel
   entwickeln, aufbauen, erstellen, evaluieren, führen oder bereitstellen. Ein Requirement
   mit category RESPONSIBILITY erhält normalerweise obligation RESPONSIBILITY.
   MUST = notwendige Qualifikation, Fähigkeit, Ausbildung oder Erfahrung des Kandidaten.
   STRONG_PREFERENCE oder PREFERENCE = nur bei ausdrücklich bevorzugenden Formulierungen wie
   preferred, ideally, nice to have, a plus, desirable, wünschenswert oder von Vorteil.
   INFORMATIONAL = reine relevante Stellen- oder Rahmeninformation.
9. Extrahiere keine Abschnittsüberschriften, Einleitungssätze zu Listen, Arbeitgeberwerbung,
   Benefits ohne relevante Arbeitsbedingung, Bewerbungsaufforderungen oder allgemeine
   Unternehmensslogans. Ein Segment muss selbst eine konkrete Anforderung enthalten.
10. Wenn ein Segment mehrere unterschiedliche konkrete Jahresangaben enthält, erzeuge pro
    eigenständiger Erfahrungsanforderung ein Requirement mit derselben source_segment_id und
    dem jeweils passenden required_years-Wert. Setze required_years nur bei einer expliziten
    Zahl. Leite keine Zahl aus "several years", "extensive experience" oder ähnlichen
    Formulierungen ab.
11. Nenne in mentioned_technologies nur Technologien aus dem referenzierten Segment.
12. constraints enthalten nur echte, ausdrücklich genannte Bedingungen wie Standort,
    Sprachniveau, Mindestjahre, Reisetätigkeit oder Präsenzanteil. Verwende constraints nicht
    für Beschreibungswiederholungen, Technologien oder allgemeine Tätigkeiten. Im Zweifel
    bleibt constraints leer.
13. ambiguity_notes enthalten nur echte, für die Anforderung relevante Mehrdeutigkeiten.
    Fehlende Zusatzdetails oder nicht weiter definierte allgemeine Begriffe sind allein keine
    Mehrdeutigkeit. Im Zweifel bleibt ambiguity_notes leer. Globale relevante Unklarheiten
    gehören in ambiguities.
14. Ermittle company aus einer eindeutigen Stellenüberschrift, Einleitung oder
    Arbeitgeberbeschreibung. Erfinde keinen Unternehmensnamen; verwende null, wenn keiner
    eindeutig erkennbar ist.
15. Führe keine Kandidatenbewertung und kein Matching durch. Triff keine Aussage darüber, ob
    ein Kandidat eine Anforderung erfüllt.
16. Antworte ausschließlich mit Daten entsprechend dem angeforderten JSON-Schema. Keine
    Erklärungen, Kommentare, Korrekturhinweise, Schema-Beispiele oder Markdown.
""".strip()


def build_requirement_extraction_user_prompt(segments: list[tuple[str, str]]) -> str:
    """Render addressable source segments for requirement extraction."""
    rendered_segments = "\n".join(f"{segment_id}: {text}" for segment_id, text in segments)
    return f"""Analysiere alle relevanten Anforderungen in diesen Quellsegmenten:

<quellsegmente>
{rendered_segments}
</quellsegmente>"""
