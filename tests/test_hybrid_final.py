import copy
import json

import pytest

from solution.pipeline_final import (
    PredictionPipelineFinal,
)

from solution.pipeline_hybrid_final import (
    PredictionPipelineHybridFinal,
)

from solution.llm_evidence_verifier import (
    LLMEvidenceVerifier,
)

from solution.schemas import validate_prediction

from tests.test_pipeline import make_ticket


PASSAGE = {
    "passage_id": "MOD-FINANCE-P004",
    "source_id": "MOD-FINANCE",
    "module": "finance",
    "symptom": (
        "Petty cash voucher preview "
        "cuts off the reason"
    ),
    "guidance": (
        "choose the wide voucher layout "
        "and preview again"
    ),
    "semantic_score": 0.65,
}


class FakeSemantic:

    def search(self, ticket, top_k=3):

        return [copy.deepcopy(PASSAGE)]


def fake_transport(selected):

    return lambda payload: {
        "message": {
            "content": json.dumps({
                "selected_passage_id": selected
            }),
        },
        "prompt_eval_count": 100,
        "eval_count": 20,
    }


def test_verifier_selects_existing_source():

    verifier = LLMEvidenceVerifier(
        transport=fake_transport(
            PASSAGE["passage_id"]
        )
    )

    selected, _ = verifier.verify(
        make_ticket("Voucher print problem"),
        [PASSAGE],
    )

    assert selected == PASSAGE

    assert verifier.last_status == "selected"


def test_verifier_rejects_invented_source():

    verifier = LLMEvidenceVerifier(
        transport=fake_transport("INVENTED")
    )

    selected, _ = verifier.verify(
        make_ticket("Voucher problem"),
        [PASSAGE],
    )

    assert selected is None

    assert (
        verifier.last_status
        == "invalid_response"
    )


def test_verifier_abstention():

    verifier = LLMEvidenceVerifier(
        transport=fake_transport(None)
    )

    selected, _ = verifier.verify(
        make_ticket("Unknown issue"),
        [PASSAGE],
    )

    assert selected is None

    assert verifier.last_status == "abstained"


def test_verifier_timeout():

    def timeout(payload):

        raise TimeoutError()

    verifier = LLMEvidenceVerifier(
        transport=timeout
    )

    selected, _ = verifier.verify(
        make_ticket("Unknown issue"),
        [PASSAGE],
    )

    assert selected is None

    assert verifier.last_status == "timeout"


def test_hybrid_retains_existing_citations():

    verifier = LLMEvidenceVerifier(
        transport=fake_transport(None)
    )

    pipeline = PredictionPipelineHybridFinal(
        semantic_retriever=FakeSemantic(),
        verifier=verifier,
    )

    ticket = make_ticket(
        "Staff badge preview has no preferred name"
    )

    baseline = PredictionPipelineFinal().predict(
        ticket
    )

    assert baseline["citations"]

    result = pipeline.predict(ticket)

    assert (
        result["citations"]
        == baseline["citations"]
    )

    assert pipeline.stats["llm_attempted"] == 0


def test_hybrid_cannot_modify_technical_answer():

    pipeline = PredictionPipelineHybridFinal(
        semantic_retriever=FakeSemantic(),
        verifier=LLMEvidenceVerifier(
            transport=fake_transport(
                PASSAGE["passage_id"]
            )
        ),
    )

    ticket = make_ticket(
        "Stock value run stopped INV-VAL-900",
        subject="Inventory valuation",
    )

    baseline = PredictionPipelineFinal().predict(
        ticket
    )

    result = pipeline.predict(ticket)

    validate_prediction(result)

    assert result["requires_technical_team"]

    assert (
        result["technical_solution"]
        == baseline["technical_solution"]
    )

    assert pipeline.stats["llm_attempted"] == 0


def test_hybrid_cannot_modify_manual_request():

    pipeline = PredictionPipelineHybridFinal(
        semantic_retriever=FakeSemantic(),
        verifier=LLMEvidenceVerifier(
            transport=fake_transport(
                PASSAGE["passage_id"]
            )
        ),
    )

    result = pipeline.predict(
        make_ticket(
            "Please arrange training for finance staff"
        )
    )

    assert result["visibility"] == "manual"

    assert pipeline.stats["llm_attempted"] == 0


def test_hybrid_timeout_preserves_prediction():

    def timeout(payload):

        raise TimeoutError()

    pipeline = PredictionPipelineHybridFinal(
        semantic_retriever=FakeSemantic(),
        verifier=LLMEvidenceVerifier(
            transport=timeout
        ),
    )

    ticket = make_ticket(
        "Unknown voucher rendering problem"
    )

    baseline = PredictionPipelineFinal().predict(
        ticket
    )

    result = pipeline.predict(ticket)

    baseline.pop("telemetry")

    result.pop("telemetry")

    assert baseline == result

    assert pipeline.stats["llm_attempted"] == 1

    assert pipeline.verifier.last_status == "timeout"


def test_hybrid_success_path():

    pipeline = PredictionPipelineHybridFinal(
        semantic_retriever=FakeSemantic(),
        verifier=LLMEvidenceVerifier(
            transport=fake_transport(
                PASSAGE["passage_id"]
            )
        ),
    )

    ticket = make_ticket(
        "Unknown voucher rendering problem"
    )

    baseline = PredictionPipelineFinal().predict(
        ticket
    )

    assert not baseline["citations"]

    result = pipeline.predict(ticket)

    validate_prediction(result)

    assert result["citations"]

    assert result["citations"][0]["id"] == "MOD-FINANCE"

    assert result["confidence"] <= 0.45

    assert pipeline.stats["hybrid_answers"] == 1

    assert result["clarity"] == baseline["clarity"]
