import application_agent


def test_package_can_be_imported() -> None:
    assert application_agent.__package__ == "application_agent"
