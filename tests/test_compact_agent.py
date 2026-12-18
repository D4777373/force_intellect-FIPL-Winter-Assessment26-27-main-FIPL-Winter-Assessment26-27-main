import json

from solution.compact_agent import CompactAgent
from solution.pipeline_v5 import PredictionPipelineV5
from solution.pipeline_v3 import PredictionPipelineV3

from solution.schemas import validate_prediction
from solution.viewer import build_role_view

from tests.test_pipeline import make_ticket


def fake_response(
    clear=True,
    module="finance",
):

    return {
        "message": {
            "content": json.dumps({
                "is_clear": clear,
                "module": module,
            }),
        },

        "prompt_eval_count": 100,

        "eval_count": 18,
    }


def test_compact_valid_response():

    agent = CompactAgent(
        transport=lambda payload: fake_response()
    )

    decision, usage = agent.analyze({
        "ticket_text": "Supplier bill failed."
    })

    assert decision is not None

    assert decision["is_clear"]

    assert decision["module"] == "finance"

    assert usage["input_tokens"] == 100

    assert usage["output_tokens"] == 18


def test_compact_invalid_module():

    agent = CompactAgent(
        transport=lambda payload: fake_response(
            module="administrator"
        )
    )

    decision, _ = agent.analyze({
        "ticket_text": "Test"
    })

    assert decision is None


def test_compact_fixed_context():

    def transport(payload):

        options = payload["options"]

        assert options["num_ctx"] == 2048

        assert options["num_predict"] == 48

        assert options["num_thread"] == 8

        assert payload["stream"] is False

        return fake_response()

    agent = CompactAgent(
        threads=8,
        transport=transport,
    )

    agent.analyze({
        "ticket_text": "Bill failed."
    })


def test_compact_excludes_retrieved_sources():

    def transport(payload):

        serialized = json.dumps(payload)

        assert "PRIVATE_CANARY" not in serialized

        return fake_response()

    agent = CompactAgent(
        transport=transport
    )

    agent.analyze({
        "ticket_text": "Bill failed.",

        "retrieved_sources": [
            "PRIVATE_CANARY"
        ],
    })


def test_compact_pipeline_prediction():

    agent = CompactAgent(
        transport=lambda payload: fake_response()
    )

    pipeline = PredictionPipelineV5(
        agent=agent
    )

    prediction = pipeline.predict(
        make_ticket(
            "Supplier bill cannot post FIN-AP-217"
        )
    )

    validate_prediction(prediction)

    assert prediction["telemetry"]["model"].startswith(
        "v5-compact:"
    )

    assert pipeline.agent_stats["succeeded"] == 1


def test_compact_timeout_fallback():

    def transport(payload):

        raise TimeoutError("PRIVATE_CANARY")

    agent = CompactAgent(
        transport=transport
    )

    pipeline = PredictionPipelineV5(
        agent=agent
    )

    prediction = pipeline.predict(
        make_ticket(
            "Supplier bill cannot post"
        )
    )

    validate_prediction(prediction)

    assert prediction["telemetry"]["model"] == (
        "v3-fallback"
    )

    assert "PRIVATE_CANARY" not in json.dumps(
        prediction
    )

    assert pipeline.agent_stats["failed"] == 1


def test_compact_preserves_technical_routing():

    agent = CompactAgent(
        transport=lambda payload: fake_response(
            clear=True,
            module="sales",
        )
    )

    pipeline = PredictionPipelineV5(
        agent=agent
    )

    prediction = pipeline.predict(
        make_ticket(
            "Stock value run stopped INV-VAL-900",
            subject="Inventory valuation",
        )
    )

    assert prediction["requires_technical_team"]

    view = build_role_view(
        prediction,
        role="client",
    )

    assert "technical_solution" not in view

    assert view["technical_access"] == "denied"


def test_compact_unclear_missing_information():

    agent = CompactAgent(
        transport=lambda payload: fake_response(
            clear=False,
            module="other",
        )
    )

    pipeline = PredictionPipelineV5(
        agent=agent
    )

    prediction = pipeline.predict(
        make_ticket(
            "System not working",
            subject="Urgent",
        )
    )

    validate_prediction(prediction)

    assert not prediction["clarity"]["is_clear"]

    assert prediction["clarity"]["missing_information"]


def test_fallback_preserves_v3_decisions():

    def transport(payload):

        raise TimeoutError()

    agent = CompactAgent(
        transport=transport
    )

    pipeline = PredictionPipelineV5(
        agent=agent
    )

    baseline = PredictionPipelineV3()

    ticket = make_ticket(
        "Stock value run stopped INV-VAL-900",
        subject="Inventory valuation",
    )

    original = baseline.predict(ticket)

    fallback = pipeline.predict(ticket)

    original.pop("telemetry")
    fallback.pop("telemetry")

    assert original == fallback


def test_compact_token_accounting():

    agent = CompactAgent(
        transport=lambda payload: fake_response()
    )

    pipeline = PredictionPipelineV5(
        agent=agent
    )

    prediction = pipeline.predict(
        make_ticket("Supplier bill failed.")
    )

    telemetry = prediction["telemetry"]

    assert telemetry["input_tokens"] == 100

    assert telemetry["output_tokens"] == 18

    assert telemetry["cost_usd"] == 0.0
