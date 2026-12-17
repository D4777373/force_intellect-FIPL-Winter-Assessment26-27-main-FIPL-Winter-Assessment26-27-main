import json
import math
import time
from pathlib import Path
from statistics import mean, median

from .config import CANDIDATE_NAME
from .knowledge_base import write_json
from .pipeline import PredictionPipeline
from .metrics import (
    calculate_metrics,
    confusion_counts,
)
from .schemas import (
    validate_ticket,
    validate_prediction,
    validate_metrics,
)


def load_gold_records(path):

    with Path(path).open(
        encoding="utf-8"
    ) as file:

        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(
            "Gold dataset must contain a list."
        )

    if not records:
        raise ValueError(
            "Gold dataset is empty."
        )

    seen_ids = set()

    for record in records:

        if not isinstance(record, dict):
            raise ValueError(
                "Invalid evaluation record."
            )

        ticket = record["input"]
        gold = record["gold"]

        validate_ticket(ticket)

        ticket_id = ticket["ticket_id"]

        if ticket_id in seen_ids:
            raise ValueError(
                "Duplicate evaluation ticket."
            )

        seen_ids.add(ticket_id)

        for key in (
            "solvable_by_ai",
            "is_clear",
            "requires_technical_team",
        ):

            if type(gold[key]) is not bool:
                raise ValueError(
                    "Invalid gold boolean label."
                )

        source_ids = gold["relevant_source_ids"]

        if not isinstance(source_ids, list):
            raise ValueError(
                "Invalid gold citation list."
            )

        if not all(
            isinstance(item, str)
            for item in source_ids
        ):

            raise ValueError(
                "Invalid gold citation identifier."
            )

    return records


def build_diagnostics(records, predictions):

    n = len(predictions)

    clarity = confusion_counts(
        [
            not r["gold"]["is_clear"]
            for r in records
        ],
        [
            not p["clarity"]["is_clear"]
            for p in predictions
        ],
    )

    technical = confusion_counts(
        [
            r["gold"]["requires_technical_team"]
            for r in records
        ],
        [
            p["requires_technical_team"]
            for p in predictions
        ],
    )

    latencies = sorted(
        p["telemetry"]["latency_ms"]
        for p in predictions
    )

    within_limit = sum(
        latency <= 15000
        for latency in latencies
    )

    misses = []

    module_correct = 0
    module_total = 0

    citation_eligible = 0
    citation_hits = 0

    for record, prediction in zip(
        records, predictions
    ):

        gold = record["gold"]

        errors = []

        if (
            gold["solvable_by_ai"]
            != prediction["solvable_by_ai"]["value"]
        ):
            errors.append("solvability")

        if (
            gold["is_clear"]
            != prediction["clarity"]["is_clear"]
        ):
            errors.append("clarity")

        if (
            gold["requires_technical_team"]
            != prediction["requires_technical_team"]
        ):
            errors.append("technical_routing")

        gold_module = gold.get("module")

        if isinstance(gold_module, str):

            module_total += 1

            if (
                gold_module
                == prediction["classification"]["module"]
            ):

                module_correct += 1

            else:

                errors.append("module")

        relevant_ids = set(
            gold["relevant_source_ids"]
        )

        predicted_ids = {
            c["id"]
            for c in prediction["citations"]
        }

        if relevant_ids:

            citation_eligible += 1

            if relevant_ids & predicted_ids:

                citation_hits += 1

            else:

                errors.append("citation")

        if errors:

            misses.append({
                "ticket_id": prediction["ticket_id"],
                "error_categories": errors,
            })

    fallback_count = sum(
        p["solvable_by_ai"]["reason"].startswith(
            "Automated processing could not"
        )
        for p in predictions
    )

    return {
        "clarity_confusion_matrix": clarity,

        "technical_confusion_matrix": technical,

        "module_accuracy": (
            round(module_correct / module_total, 4)
            if module_total
            else None
        ),

        "module_labels_available": module_total,

        "citation_eligible_tickets": citation_eligible,

        "citation_hits": citation_hits,

        "fallback_predictions": fallback_count,

        "schema_valid_predictions": n,

        "average_latency_ms": round(
            mean(latencies), 4
        ),

        "median_latency_ms": round(
            median(latencies), 4
        ),

        "p95_latency_ms": latencies[
            math.ceil(0.95 * n) - 1
        ],

        "maximum_latency_ms": max(latencies),

        "within_15_seconds_pct": round(
            100 * within_limit / n, 2
        ),

        "latency_target_met": (
            within_limit / n >= 0.95
        ),

        "tickets_with_errors": misses,
    }


def evaluate_file(
    gold_path,
    output_path,
    pipeline=None
):

    start_time = time.perf_counter()

    gold_path = Path(gold_path)
    output_path = Path(output_path)

    if gold_path.resolve() == output_path.resolve():

        raise ValueError(
            "Gold and output paths must differ."
        )

    records = load_gold_records(gold_path)

    if pipeline is None:

        pipeline = PredictionPipeline()

    predictions = []

    # Predictions receive only the incoming ticket.
    # Gold labels never enter the prediction pipeline.
    for record in records:

        prediction = pipeline.predict(
            record["input"]
        )

        validate_prediction(prediction)

        predictions.append(prediction)

    metrics = calculate_metrics(
        records,
        predictions
    )

    result = {
        "schema_version": "1.0",

        "candidate_name": CANDIDATE_NAME,

        "dataset": gold_path.name,

        "n_tickets": len(records),

        "metrics": metrics,
    }

    # Enforce the official submission schema.
    validate_metrics(result)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_json(output_path, result)

    diagnostics = build_diagnostics(
        records,
        predictions
    )

    diagnostics["evaluation_latency_ms"] = round(
        (
            time.perf_counter() - start_time
        ) * 1000,
        4
    )

    return result, diagnostics
