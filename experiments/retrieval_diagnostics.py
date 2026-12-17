import json
from collections import Counter

from solution.evaluation import load_gold_records
from solution.pipeline import PredictionPipeline
from solution.evidence import select_evidence


def main():

    records = load_gold_records(
        "data/tickets/practice_tickets.json"
    )

    pipeline = PredictionPipeline()

    cases = []

    # Complete prediction generation before
    # comparing with evaluation labels.

    for record in records:

        ticket = record["input"]

        results = pipeline.retriever.search_ticket(
            ticket
        )

        evidence = select_evidence(results)

        prediction = pipeline.predict(ticket)

        cases.append({
            "ticket_id": ticket["ticket_id"],

            "retrieved_ids": [
                result.source_id
                for result in results
            ],

            "evidence_ids": [
                result.source_id
                for result in evidence
            ],

            "prediction": prediction,
        })

    total_eligible = 0
    retrieval_hits = 0
    evidence_hits = 0
    citation_hits = 0

    failures = Counter()

    for record, case in zip(records, cases):

        gold = record["gold"]

        relevant = set(
            gold["relevant_source_ids"]
        )

        if not relevant:
            continue

        total_eligible += 1

        prediction = case["prediction"]

        retrieved = set(
            case["retrieved_ids"]
        )

        evidence = set(
            case["evidence_ids"]
        )

        cited = {
            citation["id"]
            for citation in prediction["citations"]
        }

        retrieval_hit = bool(
            relevant & retrieved
        )

        evidence_hit = bool(
            relevant & evidence
        )

        citation_hit = bool(
            relevant & cited
        )

        retrieval_hits += retrieval_hit
        evidence_hits += evidence_hit
        citation_hits += citation_hit

        if citation_hit:

            category = "correct_citation"

        elif not retrieval_hit:

            category = "retrieval_miss"

        elif not evidence_hit:

            category = "evidence_filter_miss"

        elif not prediction[
            "solvable_by_ai"
        ]["value"]:

            category = "out_of_scope_gate"

        elif not prediction[
            "clarity"
        ]["is_clear"]:

            category = "clarity_gate"

        else:

            category = "answer_selection_miss"

        failures[category] += 1

        print(
            f'{case["ticket_id"]}: '
            f'{category}'
        )

    print("\n===== RETRIEVAL DIAGNOSTICS =====")

    print(
        "Eligible tickets:",
        total_eligible
    )

    print(
        "Retrieval hits:",
        retrieval_hits
    )

    print(
        "Evidence hits:",
        evidence_hits
    )

    print(
        "Final citation hits:",
        citation_hits
    )

    if total_eligible:

        print(
            "Retrieval hit rate:",
            round(
                retrieval_hits / total_eligible,
                4
            )
        )

        print(
            "Evidence hit rate:",
            round(
                evidence_hits / total_eligible,
                4
            )
        )

        print(
            "Final citation hit rate:",
            round(
                citation_hits / total_eligible,
                4
            )
        )

    print("\n===== FAILURE BREAKDOWN =====")

    print(
        json.dumps(
            dict(failures),
            indent=2
        )
    )


if __name__ == "__main__":
    main()
