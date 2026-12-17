import json

import pytest

from solution.batch import (
    read_input_tickets,
    write_predictions,
    predict_file,
)

from solution.pipeline import PredictionPipeline
from solution.retrieval import BaselineRetriever
from solution.schemas import validate_prediction

from tests.test_pipeline import make_ticket


def create_input_file(path, tickets):

    with path.open(
        "w", encoding="utf-8"
    ) as file:

        for ticket in tickets:

            file.write(
                json.dumps(ticket) + "\n"
            )

    return path


def read_predictions(path):

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


@pytest.fixture
def tickets():

    return [
        make_ticket(
            "Old month bill cannot post FIN-AP-217.",
            ticket_id="T-99101",
        ),
        make_ticket(
            "Stock value run stopped INV-VAL-900.",
            ticket_id="T-99102",
        ),
        make_ticket(
            "Please train our finance team.",
            ticket_id="T-99103",
        ),
    ]


def test_read_input(tmp_path, tickets):

    path = create_input_file(
        tmp_path / "input.jsonl",
        tickets
    )

    assert read_input_tickets(path) == tickets


def test_batch_prediction_count(tmp_path, tickets):

    source = create_input_file(
        tmp_path / "input.jsonl",
        tickets
    )

    destination = tmp_path / "output.jsonl"

    stats = predict_file(
        source,
        destination
    )

    assert stats["input_tickets"] == 3

    assert stats["predictions_written"] == 3

    assert stats["fallback_predictions"] == 0

    assert len(
        read_predictions(destination)
    ) == 3


def test_batch_preserves_order(tmp_path, tickets):

    source = create_input_file(
        tmp_path / "input.jsonl",
        tickets
    )

    destination = tmp_path / "output.jsonl"

    predict_file(source, destination)

    predictions = read_predictions(
        destination
    )

    assert [
        item["ticket_id"]
        for item in predictions
    ] == [
        item["ticket_id"]
        for item in tickets
    ]


def test_batch_schema_validity(tmp_path, tickets):

    source = create_input_file(
        tmp_path / "input.jsonl",
        tickets
    )

    destination = tmp_path / "output.jsonl"

    predict_file(source, destination)

    for prediction in read_predictions(
        destination
    ):

        validate_prediction(prediction)


def test_output_file_permissions(tmp_path, tickets):

    source = create_input_file(
        tmp_path / "input.jsonl",
        tickets
    )

    destination = tmp_path / "output.jsonl"

    predict_file(source, destination)

    assert (
        destination.stat().st_mode & 0o777
        == 0o600
    )


def test_malformed_json_rejected(tmp_path):

    path = tmp_path / "invalid.jsonl"

    path.write_text(
        "{invalid json}\n"
    )

    with pytest.raises(ValueError):

        read_input_tickets(path)


def test_invalid_ticket_rejected(tmp_path):

    path = create_input_file(
        tmp_path / "invalid.jsonl",
        [{"subject": "Missing required fields"}]
    )

    with pytest.raises(ValueError):

        read_input_tickets(path)


def test_duplicate_ticket_ids_rejected(
    tmp_path, tickets
):

    path = create_input_file(
        tmp_path / "duplicate.jsonl",
        [tickets[0], tickets[0]]
    )

    with pytest.raises(ValueError):

        read_input_tickets(path)


def test_empty_batch(tmp_path):

    source = tmp_path / "empty.jsonl"

    source.write_text("")

    destination = tmp_path / "output.jsonl"

    stats = predict_file(
        source,
        destination
    )

    assert stats["input_tickets"] == 0

    assert stats["predictions_written"] == 0

    assert destination.read_text() == ""


def test_same_input_output_rejected(
    tmp_path, tickets
):

    path = create_input_file(
        tmp_path / "input.jsonl",
        tickets
    )

    original = path.read_bytes()

    with pytest.raises(ValueError):

        predict_file(path, path)

    assert path.read_bytes() == original


def test_existing_output_preserved_on_invalid_input(
    tmp_path
):

    source = tmp_path / "invalid.jsonl"

    source.write_text("{invalid}\n")

    destination = tmp_path / "output.jsonl"

    destination.write_text("previous output\n")

    with pytest.raises(ValueError):

        predict_file(source, destination)

    assert destination.read_text() == (
        "previous output\n"
    )


def test_atomic_write_failure_preserves_output(
    tmp_path
):

    destination = tmp_path / "output.jsonl"

    destination.write_text("previous output\n")

    def broken_predictions():

        yield {"ticket_id": "T-99101"}

        raise RuntimeError("Simulated write failure")

    with pytest.raises(RuntimeError):

        write_predictions(
            destination,
            broken_predictions()
        )

    assert destination.read_text() == (
        "previous output\n"
    )


def test_single_failure_does_not_stop_batch(
    tmp_path, tickets
):

    real_retriever = BaselineRetriever()

    class PartiallyBrokenRetriever:

        def search_ticket(self, ticket):

            if ticket["ticket_id"] == "T-99102":

                raise RuntimeError(
                    "PRIVATE_FAILURE_CANARY"
                )

            return real_retriever.search_ticket(
                ticket
            )

    pipeline = PredictionPipeline(
        retriever=PartiallyBrokenRetriever()
    )

    source = create_input_file(
        tmp_path / "input.jsonl",
        tickets
    )

    destination = tmp_path / "output.jsonl"

    stats = predict_file(
        source,
        destination,
        pipeline=pipeline,
    )

    predictions = read_predictions(
        destination
    )

    assert len(predictions) == 3

    assert stats["fallback_predictions"] == 1

    assert predictions[1]["visibility"] == "manual"

    assert predictions[2]["ticket_id"] == "T-99103"

    assert "PRIVATE_FAILURE_CANARY" not in (
        destination.read_text()
    )

    for prediction in predictions:

        validate_prediction(prediction)
