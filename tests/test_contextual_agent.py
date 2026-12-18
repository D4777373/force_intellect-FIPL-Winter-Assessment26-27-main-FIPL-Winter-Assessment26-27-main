import json

import pytest

from solution.contextual_agent import (
    ContextualAgent,
)

from solution.fused_passages import (
    FusedPassageRetriever,
)

from solution.pipeline_contextual import (
    PredictionPipelineContextual,
)

from solution.pipeline_final import (
    PredictionPipelineFinal,
)

from tests.test_pipeline import make_ticket


PASSAGE = {
    "passage_id": "TEST-P001",
    "source_id": "TEST",
    "module": "inventory",
    "symptom": "Equipment loan remains overdue",
    "guidance": "Confirm return and update the loan",
    "semantic_score": 0.65,
    "score": 0.40,
}


def mock_response(
    intent="support",
    choice=1,
    confirmation=True,
):

    def transport(payload):

        return {
            "message": {
                "content": json.dumps({
                    "intent": intent,
                    "choice": choice,
                    "needs_confirmation":
                        confirmation,
                }),
            },

            "prompt_eval_count": 100,
            "eval_count": 20,
        }

    return transport


def test_support_intent():

    agent = ContextualAgent(
        transport=mock_response()
    )

    decision, _ = agent.assess(
        make_ticket(
            "Returned equipment remains overdue"
        ),
        [PASSAGE],
    )

    assert decision["intent"] == "support"

    assert decision["choice"] == 1

    assert agent.last_status == "selected"


def test_manual_intent():

    agent = ContextualAgent(
        transport=mock_response(
            intent="manual",
            choice=0,
        )
    )

    decision, _ = agent.assess(
        make_ticket("Arrange staff training"),
        [PASSAGE],
    )

    assert decision["intent"] == "manual"

    assert decision["choice"] == 0


def test_invalid_intent():

    agent = ContextualAgent(
        transport=mock_response(
            intent="administrator"
        )
    )

    decision, _ = agent.assess(
        make_ticket("Test ticket"),
        [PASSAGE],
    )

    assert decision is None

    assert agent.last_status == "invalid_response"


def test_invented_candidate_rejected():

    agent = ContextualAgent(
        transport=mock_response(choice=99)
    )

    decision, _ = agent.assess(
        make_ticket("Test ticket"),
        [PASSAGE],
    )

    assert decision is None


def test_manual_cannot_select_repair():

    agent = ContextualAgent(
        transport=mock_response(
            intent="manual",
            choice=1,
        )
    )

    decision, _ = agent.assess(
        make_ticket("Arrange training"),
        [PASSAGE],
    )

    assert decision is None


def test_timeout():

    def transport(payload):

        raise TimeoutError()

    agent = ContextualAgent(
        transport=transport
    )

    decision, _ = agent.assess(
        make_ticket("Test ticket"),
        [PASSAGE],
    )

    assert decision is None

    assert agent.last_status == "timeout"


class FakeRetriever:

    def search(self, ticket, top_k=3):

        return [PASSAGE.copy()]


def test_fusion_combines_retrieval_methods():

    retriever = FusedPassageRetriever(
        lexical=FakeRetriever(),
        semantic=FakeRetriever(),
    )

    results = retriever.search(
        make_ticket("Equipment loan")
    )

    assert len(results) == 1

    assert set(
        results[0]["retrieval_methods"]
    ) == {"lexical", "semantic"}


def test_restricted_ticket_never_reaches_llm():

    agent = ContextualAgent(
        transport=mock_response()
    )

    pipeline = PredictionPipelineContextual(
        retriever=FakeRetriever(),
        agent=agent,
    )

    result = pipeline.predict(
        make_ticket(
            "Stock value run stopped INV-VAL-900",
            subject="Inventory valuation",
        )
    )

    assert result["requires_technical_team"]

    assert agent.stats["attempted"] == 0


def test_existing_grounded_answer_preserved():

    ticket = make_ticket(
        "Staff badge preview has no preferred name"
    )

    original = PredictionPipelineFinal().predict(
        ticket
    )

    agent = ContextualAgent(
        transport=mock_response()
    )

    pipeline = PredictionPipelineContextual(
        retriever=FakeRetriever(),
        agent=agent,
    )

    result = pipeline.predict(ticket)

    assert original["citations"]

    assert (
        result["citations"]
        == original["citations"]
    )

    assert agent.stats["attempted"] == 0


def test_manual_review_can_be_disabled():

    agent = ContextualAgent(
        transport=mock_response()
    )

    pipeline = PredictionPipelineContextual(
        retriever=FakeRetriever(),
        agent=agent,
        review_manual=False,
    )

    result = pipeline.predict(
        make_ticket(
            "Please arrange training for staff"
        )
    )

    assert result["visibility"] == "manual"

    assert agent.stats["attempted"] == 0
