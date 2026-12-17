import json

import pytest

from solution.retrieval import SearchResult
from solution.evidence import (
    select_evidence,
    build_citations,
)
from solution.routing import decide_routing
from solution.answer_builder import (
    AnswerBuilder,
    contains_restricted_content,
)
from solution.confidence import (
    calculate_confidence,
)


def make_analysis(
    solvable=True,
    clear=True
):

    return {
        "solvable_by_ai": {
            "value": solvable,
            "confidence": 0.8,
            "reason": "Test analysis",
        },
        "clarity": {
            "is_clear": clear,
            "missing_information": [],
            "suggested_rewrite": None,
        },
        "classification": {
            "module": "inventory"
        },
    }


def make_result(
    technical=False,
    score=0.60,
    tokens=("stock", "valuation"),
    source_id="TEST-1"
):

    return SearchResult(
        source_id=source_id,
        source_type="ticket",
        module="inventory",
        score=score,
        matched_tokens=tokens,
        resolved_by_role=(
            "developer"
            if technical
            else "support"
        ),
        is_technical=technical,
    )


@pytest.fixture
def builder():

    return AnswerBuilder(
        public_solutions={
            "TEST-1": {
                "summary": (
                    "Check the selected stock store."
                ),
                "steps": [
                    "Verify the selected store."
                ],
                "audience": "client",
            }
        },
        private_solutions={
            "TEST-1": {
                "root_cause": (
                    "Restricted database failure."
                ),
                "solution": (
                    "Private developer procedure."
                ),
                "resolution_steps": [
                    "PRIVATE_REPAIR_CANARY_123"
                ],
            }
        },
    )


def test_weak_evidence_rejected():

    result = make_result(
        score=0.10,
        tokens=("not",)
    )

    assert select_evidence(
        [result]
    ) == []


def test_strong_evidence_accepted():

    result = make_result()

    assert select_evidence(
        [result]
    ) == [result]


def test_matching_error_code():

    result = make_result(
        score=0.10,
        tokens=("inv-val-900",)
    )

    assert select_evidence(
        [result]
    ) == [result]


def test_manual_routing():

    routing = decide_routing(
        make_analysis(solvable=False),
        [make_result()]
    )

    assert routing["visibility"] == "manual"

    assert (
        routing["requires_technical_team"]
        is False
    )


def test_unclear_routing():

    routing = decide_routing(
        make_analysis(clear=False),
        [make_result(technical=True)]
    )

    assert routing["visibility"] == "direct"

    assert (
        routing["requires_technical_team"]
        is False
    )


def test_normal_routing():

    routing = decide_routing(
        make_analysis(),
        [make_result()]
    )

    assert routing["visibility"] == "direct"


def test_technical_routing():

    routing = decide_routing(
        make_analysis(),
        [make_result(technical=True)]
    )

    assert (
        routing["visibility"]
        == "technical_restricted"
    )

    assert (
        routing["requires_technical_team"]
        is True
    )


def test_conflicting_evidence():

    results = [
        make_result(
            technical=False,
            score=0.60
        ),
        make_result(
            technical=True,
            score=0.55,
            source_id="TEST-2"
        )
    ]

    routing = decide_routing(
        make_analysis(),
        results
    )

    assert routing["conflicting_evidence"]

    assert (
        routing["requires_technical_team"]
        is True
    )


def test_public_solution(builder):

    analysis = make_analysis()

    routing = decide_routing(
        analysis,
        [make_result()]
    )

    answer = builder.build(
        analysis,
        routing
    )

    assert answer["solution"] is not None

    assert "selected stock store" in (
        answer["solution"]["summary"]
    )

    assert (
        answer["technical_solution"]
        is None
    )

    assert answer["citations"][0]["id"] == "TEST-1"


def test_technical_solution_separation(builder):

    analysis = make_analysis()

    routing = decide_routing(
        analysis,
        [make_result(technical=True)]
    )

    answer = builder.build(
        analysis,
        routing
    )

    public_fields = {
        key: value
        for key, value in answer.items()
        if key != "technical_solution"
    }

    public_json = json.dumps(
        public_fields
    )

    assert (
        "PRIVATE_REPAIR_CANARY_123"
        not in public_json
    )

    assert (
        "Restricted database failure"
        not in public_json
    )

    assert (
        "PRIVATE_REPAIR_CANARY_123"
        in answer["technical_solution"][
            "fix_steps"
        ]
    )


def test_manual_solution_is_null(builder):

    analysis = make_analysis(
        solvable=False
    )

    routing = decide_routing(
        analysis, []
    )

    answer = builder.build(
        analysis, routing
    )

    assert answer["solution"] is None

    assert (
        answer["technical_solution"]
        is None
    )


def test_unclear_solution(builder):

    analysis = make_analysis(
        clear=False
    )

    routing = decide_routing(
        analysis, []
    )

    answer = builder.build(
        analysis, routing
    )

    assert (
        "More information"
        in answer["solution"]["summary"]
    )


def test_no_evidence_solution(builder):

    analysis = make_analysis()

    routing = decide_routing(
        analysis, []
    )

    answer = builder.build(
        analysis, routing
    )

    assert "No sufficiently reliable" in (
        answer["solution"]["summary"]
    )

    assert answer["citations"] == []

    assert answer["confidence"] <= 0.25


def test_citation_quotes_excluded():

    citations = build_citations(
        [make_result(technical=True)]
    )

    assert citations[0]["quote"] is None


def test_duplicate_citations_removed():

    result = make_result()

    citations = build_citations(
        [result, result]
    )

    assert len(citations) == 1


@pytest.mark.parametrize(
    "text",
    [
        "Apply the database repair",
        "Execute SQL commands",
        "Install the hotfix",
        "Restart the valuation-worker",
    ]
)
def test_restricted_content_detection(text):

    assert contains_restricted_content(
        text
    )


def test_restricted_public_candidate_blocked():

    builder = AnswerBuilder(
        public_solutions={
            "TEST-1": {
                "summary": (
                    "Execute SQL repair."
                ),
                "steps": [
                    "Apply database changes."
                ],
                "audience": "support",
            }
        },
        private_solutions={},
    )

    analysis = make_analysis()

    routing = decide_routing(
        analysis,
        [make_result()]
    )

    answer = builder.build(
        analysis, routing
    )

    assert "Execute SQL" not in (
        answer["solution"]["summary"]
    )

    assert answer["citations"] == []


def test_confidence_range():

    analysis = make_analysis()

    routing = decide_routing(
        analysis,
        [make_result()]
    )

    confidence = calculate_confidence(
        analysis,
        routing,
        answer_available=True
    )

    assert 0 <= confidence <= 1


def test_confidence_reduced_without_answer():

    analysis = make_analysis()

    routing = decide_routing(
        analysis,
        [make_result()]
    )

    confidence = calculate_confidence(
        analysis,
        routing,
        answer_available=False
    )

    assert confidence <= 0.25
