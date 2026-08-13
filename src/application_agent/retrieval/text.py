"""Central, deterministic text normalization and small bilingual vocabularies."""

import re
import unicodedata
from collections.abc import Iterable

# Deliberately small baseline vocabulary. All entries are normalized when used.
ALIASES: dict[str, frozenset[str]] = {
    "artificial intelligence": frozenset(
        {"artificial intelligence", "ai", "kuenstliche intelligenz", "ki"}
    ),
    "continuous integration": frozenset(
        {"continuous integration", "continuous delivery", "ci cd", "cicd"}
    ),
    "data pipeline": frozenset({"data pipeline", "data pipelines", "datenpipeline"}),
    "generative ai": frozenset({"generative ai", "genai", "generative ki"}),
    "machine learning": frozenset({"machine learning", "ml", "maschinelles lernen"}),
    "natural language processing": frozenset(
        {"natural language processing", "nlp", "sprachverarbeitung"}
    ),
}

STOPWORDS = frozenset(
    {
        "and",
        "der",
        "die",
        "das",
        "ein",
        "eine",
        "einer",
        "experience",
        "erfahrung",
        "for",
        "from",
        "fuer",
        "kenntnisse",
        "mit",
        "oder",
        "the",
        "und",
        "von",
        "with",
        "years",
        "jahre",
    }
)


def normalize_text(value: str) -> str:
    """Return a case- and punctuation-insensitive ASCII representation."""

    transliterated = (
        value.casefold().replace("ß", "ss").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    )
    ascii_text = unicodedata.normalize("NFKD", transliterated).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text))


def extract_keywords(*values: str) -> frozenset[str]:
    """Extract unique, meaningful baseline keywords from one or more texts."""

    tokens = set(normalize_text(" ".join(values)).split())
    return frozenset(token for token in tokens if len(token) >= 3 and token not in STOPWORDS)


def canonical_alias(value: str) -> str | None:
    """Return the canonical alias group for a complete term, if known."""

    normalized = normalize_text(value)
    for canonical, variants in ALIASES.items():
        if normalized in {normalize_text(variant) for variant in variants}:
            return canonical
    return None


def aliases_in_text(value: str) -> dict[str, frozenset[str]]:
    """Return alias spellings found in text, grouped by canonical concept."""

    normalized = f" {normalize_text(value)} "
    found: dict[str, frozenset[str]] = {}
    for canonical, variants in ALIASES.items():
        matches = {
            normalize_text(variant)
            for variant in variants
            if f" {normalize_text(variant)} " in normalized
        }
        if matches:
            found[canonical] = frozenset(matches)
    return found


def join_non_empty(values: Iterable[str | None]) -> str:
    """Join optional text fields for retrieval without changing their owners."""

    return " ".join(value for value in values if value)
