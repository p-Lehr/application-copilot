from application_agent.domain.models import JobRequirement


class RequirementEmbeddingTextBuilder:
    def build(self, requirement: JobRequirement) -> str:
        lines = [
            f"Requirement: {requirement.description}",
            f"Normalized name: {requirement.normalized_name}",
        ]
        if requirement.mentioned_technologies:
            lines.append(f"Technologies: {', '.join(requirement.mentioned_technologies)}")
        return "\n".join(lines)
