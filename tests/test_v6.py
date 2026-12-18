import json

import pytest

from solution.clarity_v6 import (
    PolicyClarityAgent,
    decide_clarity,
)

from solution.pipeline_v6 import (
    PredictionPipelineV6,
)

from solution.pipeline_v3 import (
    PredictionPipelineV3,
)

from solution.schemas import validate_prediction

from solution.viewer import build_role_view

from tests.test_pipeline import make_ticket


def fields(**changes):

    return {
        "module": "finance",
        "object": True,
        "operation": True,
        "symptom": True,
        "request": False,
        "ambiguous": False,
        **changes,
    }


@pytest.mark.parametrize(
    "description,extracted,expected",
    [
        (
            "System problem",
            fields(
                object=False,
                operation=False,
                symptom=False,
                ambiguous=True,
            ),
            False,
        ),
        (
            "Invoice total differs from order total",
            fields(operation=False),
            True,
        ),
        (
            "Finance issue",
            fields(
                object=False,
                operation=False,
                symptom=False,
            ),
            False,
        ),
        (
            "Please arrange payroll training",
            fields(
                module="hr_payroll",
                object=False,
                operation=False,
                symptom=False,
                request=True,
            ),
            True,
        ),
        (
            "Supplier bill problem",
            fields(symptom=False),
            False,
        ),
        (
            "Supplier bill failed FIN-AP-217",
            fields(symptom=False),
            True,
        ),
        (
            "Invoice problem needs more details",
            fields(ambiguous=True),
            False,
        ),
    ]
)
def test_clarity_policy(
    description,
    extracted,
    expected,
):

    result = decide_clarity(
        make_ticket(description),
        extracted,
    )

    assert result["is_clear"] is expected

    if not expected:

        assert result["missing_information"]

        assert result["suggested_rewrite"]


def fake_agent(**changes):

    def transport(payload):

        return {
            "message": {
                "content": json.dumps(
                    fields(**changes)
                )
            },
            "prompt_eval_count": 200,
            "eval_count": 40,
        }

    return PolicyClarityAgent(
        transport=transport
    )


def test_v6_prediction_schema():

    pipeline = PredictionPipelineV6(
        agent=fake_agent()
    )

    prediction = pipeline.predict(
        make_ticket(
            "Supplier bill cannot post FIN-AP-217"
        )
    )

    validate_prediction(prediction)

    assert prediction["telemetry"]["model"].startswith(
        "v6-policy:"
    )


def test_v6_technical_routing_preserved():

    pipeline = PredictionPipelineV6(
        agent=fake_agent(
            module="sales",
            ambiguous=False,
        ),
        improve_citations=True,
    )

    ticket = make_ticket(
        "Stock value run stopped INV-VAL-900",
        subject="Inventory valuation",
    )

    prediction = pipeline.predict(ticket)

    assert prediction["requires_technical_team"]

    view = build_role_view(
        prediction,
        role="client",
    )

    assert "technical_solution" not in view

    assert view["technical_access"] == "denied"


def test_v6_fallback_preserves_baseline():

    def fail(payload):

        raise TimeoutError("PRIVATE_CANARY")

    agent = PolicyClarityAgent(
        transport=fail
    )

    pipeline = PredictionPipelineV6(
        agent=agent
    )

    ticket = make_ticket(
        "Supplier bill failed"
    )

    baseline = PredictionPipelineV3().predict(
        ticket
    )

    result = pipeline.predict(ticket)

    baseline.pop("telemetry")
    result.pop("telemetry")

    assert baseline == result


def test_v6_invalid_fields_rejected():

    agent = fake_agent(
        module="administrator"
    )

    extracted, _ = agent.extract(
        make_ticket("Invalid module test")
    )

    assert extracted is None


def test_v6_manual_request_preserved():

    pipeline = PredictionPipelineV6(
        agent=fake_agent(request=True),
        improve_citations=True,
    )

    result = pipeline.predict(
        make_ticket(
            "Please arrange finance training"
        )
    )

    assert not result["solvable_by_ai"]["value"]

    assert result["visibility"] == "manual"


def test_v6_zero_api_cost():

    pipeline = PredictionPipelineV6(
        agent=fake_agent()
    )

    result = pipeline.predict(
        make_ticket("Supplier bill failed")
    )

    assert result["telemetry"]["cost_usd"] == 0
