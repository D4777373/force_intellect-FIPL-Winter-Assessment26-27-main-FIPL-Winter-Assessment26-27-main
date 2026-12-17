import math
from statistics import mean


def confusion_counts(gold, predicted):

    if len(gold) != len(predicted):
        raise ValueError(
            "Gold and prediction counts differ."
        )

    tp = fp = fn = tn = 0

    for actual, result in zip(gold, predicted):

        if actual and result:
            tp += 1

        elif not actual and result:
            fp += 1

        elif actual and not result:
            fn += 1

        else:
            tn += 1

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def binary_f1(gold, predicted):

    counts = confusion_counts(
        gold, predicted
    )

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]

    denominator = 2 * tp + fp + fn

    if denominator == 0:
        return 1.0

    return (2 * tp) / denominator


def calculate_metrics(gold_records, predictions):

    n = len(gold_records)

    if n == 0:
        raise ValueError(
            "Evaluation dataset is empty."
        )

    if n != len(predictions):
        raise ValueError(
            "Prediction count does not match gold count."
        )

    gold_solvable = []
    pred_solvable = []

    gold_unclear = []
    pred_unclear = []

    gold_technical = []
    pred_technical = []

    citation_hits = 0
    citation_eligible = 0

    costs = []

    seen_ids = set()

    for record, prediction in zip(
        gold_records, predictions
    ):

        ticket_id = record["input"]["ticket_id"]

        if ticket_id != prediction["ticket_id"]:

            raise ValueError(
                "Prediction ticket ID mismatch."
            )

        if ticket_id in seen_ids:

            raise ValueError(
                "Duplicate evaluation ticket ID."
            )

        seen_ids.add(ticket_id)

        gold = record["gold"]

        gold_solvable.append(
            gold["solvable_by_ai"]
        )

        pred_solvable.append(
            prediction["solvable_by_ai"]["value"]
        )

        # Positive class = unclear.
        gold_unclear.append(
            not gold["is_clear"]
        )

        pred_unclear.append(
            not prediction["clarity"]["is_clear"]
        )

        # Positive class = needs a developer.
        gold_technical.append(
            gold["requires_technical_team"]
        )

        pred_technical.append(
            prediction["requires_technical_team"]
        )

        relevant_ids = set(
            gold["relevant_source_ids"]
        )

        predicted_ids = {
            citation["id"]
            for citation in prediction["citations"]
        }

        if relevant_ids:

            citation_eligible += 1

            if relevant_ids & predicted_ids:
                citation_hits += 1

        cost = prediction["telemetry"]["cost_usd"]

        if not math.isfinite(cost) or cost < 0:

            raise ValueError(
                "Invalid prediction cost."
            )

        costs.append(cost)

    correct_solvable = sum(
        actual == result
        for actual, result in zip(
            gold_solvable,
            pred_solvable
        )
    )

    metrics = {
        "solvability_accuracy": round(
            correct_solvable / n, 4
        ),

        "clarity_f1": round(
            binary_f1(
                gold_unclear,
                pred_unclear
            ), 4
        ),

        "technical_routing_f1": round(
            binary_f1(
                gold_technical,
                pred_technical
            ), 4
        ),

        "citation_hit_rate": round(
            citation_hits / citation_eligible
            if citation_eligible
            else 0.0,
            4
        ),

        "avg_cost_usd_per_ticket": round(
            mean(costs), 4
        ),
    }

    return metrics
