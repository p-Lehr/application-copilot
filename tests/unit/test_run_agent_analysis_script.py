from application_agent.agent_cli import parse_arguments, result_summary
from application_agent.application import AgentRunContext, AgentRunResult
from application_agent.application.agent_state_machine import AgentStateMachine


def test_arguments_require_profile_and_derive_safe_inputs() -> None:
    arguments = parse_arguments(["job.txt", "--profile-id", "profile-1"])

    assert arguments.job_file.name == "job.txt"
    assert arguments.profile_id == "profile-1"
    assert arguments.job_id is None


def test_normal_summary_does_not_expose_input_payloads() -> None:
    state = AgentStateMachine().initialize("job-1")
    result = AgentRunResult(
        state=state,
        context=AgentRunContext(
            profile_id="profile-1",
            job_text="TOP-SECRET candidate evidence payload",
        ),
        termination_reason="test",
    )

    output = "\n".join(result_summary(result, duration_seconds=1.25))

    assert "TOP-SECRET" not in output
    assert "candidate evidence payload" not in output
    assert "AgentPhase: INITIALIZED" in output
    assert "Tool calls: 0" in output
