import json

from solution.rag_agent import RAGAgent
from solution.rag_context import build_rag_context
from solution.pipeline_v4 import PredictionPipelineV4

from solution.retrieval import SearchResult
from solution.viewer import build_role_view
from solution.schemas import validate_prediction

from tests.test_pipeline import make_ticket


def mock_response(decision):

    return {
        "message": {
            "content": json.dumps(decision)
        },

        "prompt_eval_count": 300,

        "eval_count": 35,
    }


def valid_decision(**overrides):

    return {
        "is_clear": True,
        "module": "finance",
        "missing_information": [],
        "selected_source_id": None,
        **overrides,
    }


def test_valid_agent_response():

    agent = RAGAgent(
        transport=lambda payload: mock_response(
            valid_decision()
        )
    )

    decision, usage = agent.analyze({}, [])

    assert decision["is_clear"]

    assert decision["module"] == "finance"

    assert usage["input_tokens"] == 300


def test_invented_source_rejected():

    agent = RAGAgent(
        transport=lambda payload: mock_response(
            valid_decision(
                selected_source_id="INVENTED-ID"
            )
        )
    )

    decision, _ = agent.analyze(
        {},
        ["VALID-ID"],
    )

    assert decision is None


def test_invalid_module_rejected():

    agent = RAGAgent(
        transport=lambda payload: mock_response(
            valid_decision(module="admin")
        )
    )

    decision, _ = agent.analyze({}, [])

    assert decision is None


def test_arbitrary_missing_text_rejected():

    agent = RAGAgent(
        transport=lambda payload: mock_response(
            valid_decision(
                is_clear=False,

                missing_information=[
                    "PRIVATE_SECRET_CANARY"
                ],
            )
        )
    )

    decision, _ = agent.analyze({}, [])

    assert decision is None


def test_context_excludes_restricted_content():

    documents = [{
        "id": "TEST-TECH",

        "source_type": "ticket",

        "module": "inventory",

        "text": "PRIVATE_SYMPTOM_CANARY",

        "solution": "PRIVATE_REPAIR_CANARY",

        "root_cause": "PRIVATE_CAUSE_CANARY",

        "resolution_steps": [
            "PRIVATE_STEP_CANARY"
        ],
    }]

    result = SearchResult(
        source_id="TEST-TECH",

        source_type="ticket",

        module="inventory",

        score=0.9,

        matched_tokens=("inventory",),

        resolved_by_role="developer",

        is_technical=True,
    )

    context = build_rag_context(
        make_ticket("Inventory problem"),
        [result],
        documents,
    )

    assert "PRIVATE_" not in json.dumps(
        context
    )


def test_agent_changes_clarity_decision():

    agent = RAGAgent(
        transport=lambda payload: mock_response(
            valid_decision(
                is_clear=False,

                module="inventory",

                missing_information=[
                    "observed_problem"
                ],
            )
        )
    )

    pipeline = PredictionPipelineV4(
        agent=agent
    )

    prediction = pipeline.predict(
        make_ticket(
            "Something wrong with inventory"
        )
    )

    validate_prediction(prediction)

    assert not prediction["clarity"]["is_clear"]

    assert prediction["clarity"][
        "missing_information"
    ]


def test_timeout_fallback():

    def broken_transport(payload):

        raise TimeoutError(
            "PRIVATE_ERROR_CANARY"
        )

    agent = RAGAgent(
        transport=broken_transport
    )

    pipeline = PredictionPipelineV4(
        agent=agent
    )

    prediction = pipeline.predict(
        make_ticket(
            "Supplier bill cannot post FIN-AP-217"
        )
    )

    validate_prediction(prediction)

    assert prediction["telemetry"]["model"] == (
        "v3-fallback"
    )

    assert "PRIVATE_ERROR_CANARY" not in (
        json.dumps(prediction)
    )


def test_agent_cannot_disable_technical_routing():

    agent = RAGAgent(
        transport=lambda payload: mock_response(
            valid_decision(
                module="sales"
            )
        )
    )

    pipeline = PredictionPipelineV4(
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


def test_model_token_telemetry():

    agent = RAGAgent(
        transport=lambda payload: mock_response(
            valid_decision()
        )
    )

    pipeline = PredictionPipelineV4(
        agent=agent
    )

    prediction = pipeline.predict(
        make_ticket(
            "Supplier bill cannot post"
        )
    )

    telemetry = prediction["telemetry"]

    assert telemetry["input_tokens"] == 300

    assert telemetry["output_tokens"] == 35

    assert telemetry["cost_usd"] == 0.0
