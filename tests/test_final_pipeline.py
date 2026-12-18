import json

from collections import Counter

import pytest

from solution.module_passages import (
    load_module_passages,
)

from solution.passage_retrieval import (
    PassageRetriever,
    normalize_terms,
)

from solution.clarity_final import (
    assess_clarity_final,
)

from solution.pipeline_final import (
    PredictionPipelineFinal,
)

from solution.pipeline_v3 import (
    PredictionPipelineV3,
)

from solution.module_answer import (
    select_passage,
    build_module_grounded_answer,
)

from solution.schemas import validate_prediction

from solution.viewer import build_role_view

from tests.test_pipeline import make_ticket


def test_module_passage_count():

    passages = load_module_passages()

    assert len(passages) == 31

    assert len({
        p["passage_id"]
        for p in passages
    }) == 31


def test_all_modules_available():

    counts = Counter(
        p["module"]
        for p in load_module_passages()
    )

    assert counts == {
        "finance": 6,
        "inventory": 7,
        "sales": 6,
        "procurement": 6,
        "hr_payroll": 6,
    }


def test_synonym_normalization():

    assert normalize_terms(
        "Voided payments"
    ) == normalize_terms(
        "Cancelled payment"
    )

    assert normalize_terms(
        "Vendor"
    ) == normalize_terms(
        "Supplier"
    )


@pytest.mark.parametrize(
    "text,expected_module",
    [
        (
            "Petty cash voucher reason "
            "is truncated in the preview",
            "finance",
        ),
        (
            "Tool loan due-back date "
            "was entered incorrectly",
            "inventory",
        ),
        (
            "Discount missing on the "
            "printed customer copy",
            "sales",
        ),
        (
            "Supplier contact changed and "
            "the order email is outdated",
            "procurement",
        ),
        (
            "Employee staff badge preview "
            "has no preferred name",
            "hr_payroll",
        ),
    ],
)
def test_relevant_passage_retrieval(
    text,
    expected_module,
):

    retriever = PassageRetriever()

    results = retriever.search(
        make_ticket(text)
    )

    assert results

    assert results[0]["module"] == (
        expected_module
    )


def test_unrelated_passage_rejected():

    retriever = PassageRetriever()

    results = retriever.search(
        make_ticket(
            "Laptop keyboard broken"
        )
    )

    assert select_passage(results) is None


def test_missing_sample_overrides_code():

    result = assess_clarity_final(
        ticket=make_ticket(
            "Upload error ABC-UP-123. "
            "No sample is available."
        ),

        module="finance",

        solvable=True,
    )

    assert not result["is_clear"]

    assert result["missing_information"]


def test_incomplete_manual_request():

    result = assess_clarity_final(
        ticket=make_ticket(
            "Arrange staff training. "
            "We are still deciding the topic."
        ),

        module="hr_payroll",

        solvable=False,
    )

    assert not result["is_clear"]


def test_clear_operational_question():

    result = assess_clarity_final(
        ticket=make_ticket(
            "How can we display the discount "
            "on the customer invoice?"
        ),

        module="sales",

        solvable=True,
    )

    assert result["is_clear"]


def test_numerical_discrepancy():

    result = assess_clarity_final(
        ticket=make_ticket(
            "Inventory summary shows 25 "
            "but physical count is 19."
        ),

        module="inventory",

        solvable=True,
    )

    assert result["is_clear"]


def test_final_prediction_schema():

    pipeline = PredictionPipelineFinal()

    prediction = pipeline.predict(
        make_ticket(
            "Staff badge preview has no "
            "preferred name"
        )
    )

    validate_prediction(prediction)

    assert pipeline.stats["fallback"] == 0


def test_citation_source_integrity():

    pipeline = PredictionPipelineFinal()

    valid_ids = {
        item["id"]
        for item in pipeline.retriever.documents
    }

    prediction = pipeline.predict(
        make_ticket(
            "Cash book misses cancelled "
            "payments when reviewing them"
        )
    )

    for citation in prediction["citations"]:

        assert citation["id"] in valid_ids

        assert "-P00" not in citation["id"]


def test_module_guidance_is_used():

    pipeline = PredictionPipelineFinal()

    prediction = pipeline.predict(
        make_ticket(
            "Staff badge preview has no "
            "preferred name"
        )
    )

    assert any(
        citation["id"] == "MOD-HR_PAYROLL"
        for citation in prediction["citations"]
    )

    assert "badge name" in json.dumps(
        prediction["solution"]
    ).lower()


def test_technical_routing_preserved():

    pipeline = PredictionPipelineFinal()

    baseline = PredictionPipelineV3()

    ticket = make_ticket(
        "Stock value run stopped INV-VAL-900",
        subject="Inventory valuation",
    )

    prediction = pipeline.predict(ticket)

    original = baseline.predict(ticket)

    assert prediction[
        "requires_technical_team"
    ] == original[
        "requires_technical_team"
    ]

    assert prediction[
        "requires_technical_team"
    ]

    view = build_role_view(
        prediction,
        role="client",
    )

    assert "technical_solution" not in view

    assert view[
        "technical_access"
    ] == "denied"


def test_manual_request_preserved():

    pipeline = PredictionPipelineFinal()

    prediction = pipeline.predict(
        make_ticket(
            "Please arrange finance training "
            "for our team."
        )
    )

    assert prediction["visibility"] == "manual"

    assert not prediction[
        "solvable_by_ai"
    ]["value"]


def test_zero_external_cost():

    pipeline = PredictionPipelineFinal()

    prediction = pipeline.predict(
        make_ticket(
            "Customer invoice printing failed"
        )
    )

    assert prediction[
        "telemetry"
    ]["cost_usd"] == 0


def test_disabled_improvements_match_v3():

    pipeline = PredictionPipelineFinal(
        improve_clarity=False,
        improve_citations=False,
    )

    ticket = make_ticket(
        "Supplier bill cannot post FIN-AP-217"
    )

    expected = PredictionPipelineV3().predict(
        ticket
    )

    actual = pipeline.predict(ticket)

    expected.pop("telemetry")

    actual.pop("telemetry")

    assert expected == actual
