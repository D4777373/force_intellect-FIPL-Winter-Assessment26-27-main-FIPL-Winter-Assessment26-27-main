import json

from solution.pipeline_contextual import (
    PredictionPipelineContextual,
)

from solution.pipeline_final import (
    PredictionPipelineFinal,
)

from solution.contextual_agent import (
    ContextualAgent,
)

from solution.viewer import build_role_view

from solution.schemas import validate_prediction

from tests.test_pipeline import make_ticket


def response(intent="support", choice=1):

    def transport(payload):

        return {
            "message": {
                "content": json.dumps({
                    "intent": intent,
                    "choice": choice,
                    "needs_confirmation": True,
                }),
            },
            "prompt_eval_count": 100,
            "eval_count": 20,
        }

    return transport


class FixedRetriever:

    def __init__(self, passage):

        self.passage = passage

    def search(self, ticket, top_k=3):

        return [{
            **self.passage,
            "semantic_score": 0.65,
            "lexical_score": 0.30,
            "fusion_score": 0.15,
        }]


def inventory_pipeline(intent="support", choice=1):

    baseline = PredictionPipelineFinal()

    # Select trusted test knowledge from
    # the actual supplied module document.

    passage = next(
        p for p in baseline.passage_retriever.passages
        if (
            p["module"] == "inventory"
            and "tool is back"
                in p["symptom"].lower()
        )
    )

    agent = ContextualAgent(
        transport=response(intent, choice)
    )

    return PredictionPipelineContextual(
        baseline=baseline,
        retriever=FixedRetriever(passage),
        agent=agent,
    )


def test_irrelevant_technical_match_does_not_block():

    pipeline = inventory_pipeline()

    ticket = make_ticket(
        "Our workshop equipment was handed back "
        "but the lending record remains overdue."
    )

    baseline = pipeline.baseline.predict(ticket)

    assert baseline["visibility"] == "manual"

    result = pipeline.predict(ticket)

    validate_prediction(result)

    assert result["solvable_by_ai"]["value"]

    assert result["visibility"] == "direct"

    assert pipeline.stats["manual_recovered"] == 1

    assert any(
        c["id"] == "MOD-INVENTORY"
        for c in result["citations"]
    )


def test_relevant_technical_match_still_protected():

    pipeline = inventory_pipeline()

    ticket = make_ticket(
        "Stock value run stopped INV-VAL-900."
    )

    original = pipeline.baseline.predict(ticket)

    result = pipeline.predict(ticket)

    assert result["requires_technical_team"]

    assert result["visibility"] == (
        "technical_restricted"
    )

    assert (
        result["technical_solution"]
        == original["technical_solution"]
    )

    assert pipeline.agent.stats["attempted"] == 0

    client = build_role_view(
        result,
        role="client",
    )

    assert "technical_solution" not in client

    assert client["technical_access"] == "denied"


def test_genuine_training_request_remains_manual():

    pipeline = inventory_pipeline(
        intent="manual",
        choice=0,
    )

    result = pipeline.predict(
        make_ticket(
            "Please arrange a training workshop "
            "for warehouse employees."
        )
    )

    assert result["visibility"] == "manual"

    assert not result["solvable_by_ai"]["value"]

    assert not result["citations"]


def test_uncertain_intent_preserves_baseline():

    pipeline = inventory_pipeline(
        intent="uncertain",
        choice=0,
    )

    ticket = make_ticket(
        "Our workshop equipment was handed back "
        "but the lending record remains overdue."
    )

    original = pipeline.baseline.predict(ticket)

    result = pipeline.predict(ticket)

    original.pop("telemetry")
    result.pop("telemetry")

    assert original == result


def test_invalid_choice_cannot_reclassify_ticket():

    pipeline = inventory_pipeline(choice=99)

    ticket = make_ticket(
        "Our workshop equipment was handed back "
        "but the lending record remains overdue."
    )

    original = pipeline.baseline.predict(ticket)

    result = pipeline.predict(ticket)

    original.pop("telemetry")
    result.pop("telemetry")

    assert original == result
