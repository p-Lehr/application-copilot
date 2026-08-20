from application_agent.domain.models import ExperienceEvidence


class EvidenceEmbeddingTextBuilder:
    def build(self, evidence: ExperienceEvidence) -> str:
        lines = [f"Claim: {evidence.claim}"]
        self._append(lines, "Context", evidence.context)
        self._append_list(lines, "Technologies", evidence.technologies)
        self._append_list(lines, "Responsibilities", evidence.responsibilities)
        self._append(lines, "Result", evidence.measurable_result)
        return "\n".join(lines)

    @staticmethod
    def _append(lines: list[str], label: str, value: str | None) -> None:
        if value is not None and value.strip():
            lines.append(f"{label}: {value}")

    @staticmethod
    def _append_list(lines: list[str], label: str, values: list[str]) -> None:
        if values:
            lines.append(f"{label}: {', '.join(values)}")
