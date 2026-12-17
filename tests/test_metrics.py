import pytest

from solution.metrics import (
    binary_f1,
    confusion_counts,
    calculate_metrics,
)


def test_perfect_f1():

    assert binary_f1(
        [True, False, True],
        [True, False, True]
    ) == 1.0


def test_no_positive_cases():

    assert binary_f1(
        [False, False],
        [False, False]
    ) == 1.0


def test_no_predicted_positives():

    assert binary_f1(
        [True, True, False],
        [False, False, False]
    ) == 0.0


def test_only_false_positives():

    assert binary_f1(
        [False, False],
        [True, True]
    ) == 0.0


def test_partial_f1():

    assert binary_f1(
        [True, True, False, False],
        [True, False, True, False]
    ) == 0.5


def test_confusion_matrix():

    result = confusion_counts(
        [True, True, False, False],
        [True, False, True, False]
    )

    assert result == {
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "tn": 1,
    }


def test_different_binary_counts():

    with pytest.raises(ValueError):

        binary_f1(
            [True],
            [True, False]
        )


def make_gold(
    ticket_id,
    solvable=True,
    clear=True,
    technical=False,
    sources=None
):

    return {
        "input": {
            "ticket_id": ticket_id
        },
        "gold": {
            "solvable_by_ai": solvable,
            "is_clear": clear,
            "requires_technical_team": technical,
            "relevant_source_ids": (
                sources if sources is not None else []
            ),
        },
    }


def make_prediction(
    ticket_id,
    solvable=True,
    clear=True,
    technical=False,
    sources=None,
    cost=0.0
):

    return {
        "ticket_id": ticket_id,
        "solvable_by_ai": {
            "value": solvable
        },
        "clarity": {
            "is_clear": clear
        },
        "requires_technical_team": technical,
        "citations": [
            {"id": source}
            for source in (sources or [])
        ],
        "telemetry": {
            "cost_usd": cost
        },
    }


def test_perfect_metrics():

    gold = [
        make_gold(
            "T-99001",
            clear=False,
            technical=True,
            sources=["SOURCE-A"],
        )
    ]

    predictions = [
        make_prediction(
            "T-99001",
            clear=False,
            technical=True,
            sources=["SOURCE-A"],
        )
    ]

    metrics = calculate_metrics(
        gold, predictions
    )

    assert metrics == {
        "solvability_accuracy": 1.0,
        "clarity_f1": 1.0,
        "technical_routing_f1": 1.0,
        "citation_hit_rate": 1.0,
        "avg_cost_usd_per_ticket": 0.0,
    }


def test_clarity_positive_class_is_unclear():

    gold = [
        make_gold("T-99001", clear=False),
        make_gold("T-99002", clear=True),
        make_gold("T-99003", clear=True),
    ]

    predictions = [
        make_prediction("T-99001", clear=False),
        make_prediction("T-99002", clear=False),
        make_prediction("T-99003", clear=False),
    ]

    result = calculate_metrics(
        gold, predictions
    )

    assert result["clarity_f1"] == 0.5


def test_citation_denominator():

    gold = [
        make_gold(
            "T-99001",
            sources=["SOURCE-A"]
        ),
        make_gold(
            "T-99002",
            sources=["SOURCE-B"]
        ),
        make_gold(
            "T-99003",
            sources=[]
        ),
    ]

    predictions = [
        make_prediction(
            "T-99001",
            sources=["SOURCE-A", "SOURCE-X"]
        ),
        make_prediction(
            "T-99002",
            sources=["SOURCE-X"]
        ),
        make_prediction(
            "T-99003",
            sources=[]
        ),
    ]

    metrics = calculate_metrics(
        gold, predictions
    )

    assert metrics["citation_hit_rate"] == 0.5


def test_no_eligible_citations():

    gold = [
        make_gold("T-99001")
    ]

    predictions = [
        make_prediction("T-99001")
    ]

    metrics = calculate_metrics(
        gold, predictions
    )

    assert metrics["citation_hit_rate"] == 0.0


def test_average_cost():

    gold = [
        make_gold("T-99001"),
        make_gold("T-99002"),
    ]

    predictions = [
        make_prediction(
            "T-99001", cost=0.01
        ),
        make_prediction(
            "T-99002", cost=0.03
        ),
    ]

    metrics = calculate_metrics(
        gold, predictions
    )

    assert (
        metrics["avg_cost_usd_per_ticket"]
        == 0.02
    )


def test_four_decimal_rounding():

    gold = [
        make_gold("T-99001"),
        make_gold("T-99002"),
        make_gold("T-99003"),
    ]

    predictions = [
        make_prediction("T-99001"),
        make_prediction("T-99002"),
        make_prediction(
            "T-99003", solvable=False
        ),
    ]

    result = calculate_metrics(
        gold, predictions
    )

    assert (
        result["solvability_accuracy"]
        == 0.6667
    )


def test_prediction_count_mismatch():

    with pytest.raises(ValueError):

        calculate_metrics(
            [make_gold("T-99001")],
            []
        )


def test_ticket_id_mismatch():

    with pytest.raises(ValueError):

        calculate_metrics(
            [make_gold("T-99001")],
            [make_prediction("T-99002")]
        )


def test_empty_evaluation():

    with pytest.raises(ValueError):

        calculate_metrics([], [])


def test_negative_cost_rejected():

    with pytest.raises(ValueError):

        calculate_metrics(
            [make_gold("T-99001")],
            [
                make_prediction(
                    "T-99001", cost=-1
                )
            ]
        )
