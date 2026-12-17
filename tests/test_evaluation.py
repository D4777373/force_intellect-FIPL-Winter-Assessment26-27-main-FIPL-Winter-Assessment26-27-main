import json

import pytest

from solution.evaluation import (
    evaluate_file,
    load_gold_records,
)

from solution.pipeline import PredictionPipeline
from solution.schemas import validate_metrics

from tests.test_pipeline import make_ticket


@pytest.fixture
def gold_file(tmp_path):

    records = [
        {
            "input": make_ticket(
                "Old month bill cannot post FIN-AP-217.",
                subject="Supplier bill posting",
                ticket_id="T-99001",
            ),
            "gold": {
                "solvable_by_ai": True,
                "is_clear": True,
                "requires_technical_team": False,
                "module": "finance",
                "relevant_source_ids": [
                    "T-10001"
                ],
            },
        },
        {
            "input": make_ticket(
                "Please train our finance team.",
                subject="Training request",
                ticket_id="T-99002",
            ),
            "gold": {
                "solvable_by_ai": False,
                "is_clear": True,
                "requires_technical_team": False,
                "module": "finance",
                "relevant_source_ids": [],
            },
        },
    ]

    path = tmp_path / "gold.json"

    path.write_text(
        json.dumps(records),
        encoding="utf-8"
    )

    return path


def test_load_gold_records(gold_file):

    records = load_gold_records(
        gold_file
    )

    assert len(records) == 2


def test_evaluation_metrics_schema(
    tmp_path, gold_file
):

    output = tmp_path / "metrics.json"

    result, diagnostics = evaluate_file(
        gold_file, output
    )

    validate_metrics(result)

    assert result["n_tickets"] == 2

    assert output.exists()

    assert (
        diagnostics["schema_valid_predictions"]
        == 2
    )


def test_gold_not_passed_to_pipeline(
    tmp_path, gold_file
):

    class CheckedPipeline:

        def __init__(self):

            self.delegate = PredictionPipeline()

        def predict(self, ticket):

            assert "gold" not in ticket

            assert (
                "relevant_source_ids"
                not in ticket
            )

            return self.delegate.predict(ticket)

    evaluate_file(
        gold_file,
        tmp_path / "metrics.json",
        pipeline=CheckedPipeline(),
    )


def test_written_metrics_match_result(
    tmp_path, gold_file
):

    output = tmp_path / "metrics.json"

    result, _ = evaluate_file(
        gold_file, output
    )

    saved = json.loads(
        output.read_text()
    )

    assert saved == result


def test_evaluation_preserves_gold_file(
    tmp_path, gold_file
):

    original = gold_file.read_bytes()

    evaluate_file(
        gold_file,
        tmp_path / "metrics.json"
    )

    assert gold_file.read_bytes() == original


def test_same_gold_output_rejected(gold_file):

    with pytest.raises(ValueError):

        evaluate_file(
            gold_file,
            gold_file
        )
