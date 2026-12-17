import json
import os
import tempfile
import time
from pathlib import Path

from jsonschema import ValidationError

from .pipeline import PredictionPipeline
from .schemas import validate_ticket


def read_input_tickets(input_path):
    """
    Validate the complete input batch.

    Reject malformed JSON, invalid ticket schemas
    and duplicate ticket IDs.
    """

    tickets = []
    seen_ids = set()

    with Path(input_path).open(
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file, start=1
        ):

            if not line.strip():
                continue

            try:
                ticket = json.loads(line)

            except json.JSONDecodeError:

                raise ValueError(
                    f"Invalid JSON at line {line_number}."
                ) from None

            try:
                validate_ticket(ticket)

            except ValidationError:

                raise ValueError(
                    f"Invalid ticket at line {line_number}."
                ) from None

            ticket_id = ticket["ticket_id"]

            if ticket_id in seen_ids:

                raise ValueError(
                    f"Duplicate ticket ID at line "
                    f"{line_number}."
                )

            seen_ids.add(ticket_id)

            tickets.append(ticket)

    return tickets


def write_predictions(output_path, predictions):
    """
    Atomically write a JSONL prediction file.

    Restricted file permissions are applied
    before sensitive content is written.
    """

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
        mode=0o700,
    )

    fd, temporary_path = tempfile.mkstemp(
        prefix=".predictions-",
        dir=path.parent,
    )

    try:

        with os.fdopen(
            fd, "w", encoding="utf-8"
        ) as file:

            os.fchmod(
                file.fileno(),
                0o600
            )

            for prediction in predictions:

                file.write(
                    json.dumps(
                        prediction,
                        ensure_ascii=False,
                        allow_nan=False,
                    ) + "\n"
                )

            file.flush()
            os.fsync(file.fileno())

        os.replace(
            temporary_path,
            path
        )

    finally:

        if os.path.exists(temporary_path):

            os.unlink(temporary_path)


def predict_file(
    input_path,
    output_path,
    pipeline=None
):

    start_time = time.perf_counter()

    input_path = Path(input_path)
    output_path = Path(output_path)

    if (
        input_path.resolve()
        == output_path.resolve()
    ):

        raise ValueError(
            "Input and output paths must differ."
        )

    tickets = read_input_tickets(input_path)

    if pipeline is None:

        pipeline = PredictionPipeline()

    predictions = []

    for ticket in tickets:

        prediction = pipeline.predict(
            ticket
        )

        predictions.append(prediction)

    write_predictions(
        output_path,
        predictions
    )

    total_latency = (
        time.perf_counter() - start_time
    ) * 1000

    within_limit = sum(
        item["telemetry"]["latency_ms"] <= 15000
        for item in predictions
    )

    fallback_count = sum(
        item["solvable_by_ai"]["reason"].startswith(
            "Automated processing could not"
        )
        for item in predictions
    )

    return {
        "input_tickets": len(tickets),

        "predictions_written": len(predictions),

        "fallback_predictions": fallback_count,

        "tickets_within_15_seconds": within_limit,

        "batch_latency_ms": round(
            total_latency, 4
        ),

        "total_cost_usd": round(
            sum(
                item["telemetry"]["cost_usd"]
                for item in predictions
            ),
            8
        ),
    }
