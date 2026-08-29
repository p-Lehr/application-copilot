"""Side-effect-free tool for expressing a structured human-review need."""

from pydantic import BaseModel

from application_agent.domain.enums import RequirementCategory
from application_agent.domain.models import HumanReviewRequest
from application_agent.domain.models.human_review import ReviewReason
from application_agent.domain.models.types import NonEmptyStr


class RequestHumanReviewInput(BaseModel):
    requirement_id: NonEmptyStr
    category: RequirementCategory
    reason: ReviewReason


class RequestHumanReviewOutput(BaseModel):
    review_request: HumanReviewRequest


class RequestHumanReviewTool:
    """Create a typed review marker without triggering workflow side effects."""

    name = "request_human_review"
    description = "Describe a requirement that needs review before automation continues."
    input_model = RequestHumanReviewInput
    output_model = RequestHumanReviewOutput

    def execute(self, tool_input: RequestHumanReviewInput) -> RequestHumanReviewOutput:
        request = HumanReviewRequest(
            requirement_id=tool_input.requirement_id,
            category=tool_input.category,
            reason=tool_input.reason,
        )
        return self.output_model(review_request=request)
