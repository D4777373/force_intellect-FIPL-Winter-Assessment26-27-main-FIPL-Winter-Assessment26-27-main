import json

from collections import Counter

from solution.pipeline_v3 import PredictionPipelineV3

from solution.analysis import analyze_ticket

from solution.routing_v3 import decide_routing_v3

from solution.evaluation import load_gold_records

from solution.answer_builder import (
    is_safe_public_solution,
)


GOLD_PATH = "data/tickets/practice_tickets.json"

OUTPUT_PATH = "experiments/final_error_analysis.json"


def source_details(result, ticket, pipeline):

    assessment = pipeline.assessor.assess(
        ticket,
        result,
    )

    public_candidate = (
        pipeline.answer_builder
        .public_solutions
        .get(result.source_id)
    )

    return {
        "source_id": result.source_id,

        "source_type": result.source_type,

        "module": result.module,

        "score": round(result.score, 4),

        "is_technical": result.is_technical,

        "matched_tokens": list(
            result.matched_tokens
        ),

        "assessment": assessment,

        "safe_public_solution_available": (
            is_safe_public_solution(
                public_candidate
            )
            if public_candidate is not None
            else False
        ),
    }


def main():

    pipeline = PredictionPipelineV3()

    records = load_gold_records(GOLD_PATH)

    clarity_errors = []

    citation_errors = []

    failure_stages = Counter()

    reports = []

    for record in records:

        ticket = record["input"]

        # Generate prediction independently
        # of the evaluation labels.

        prediction = pipeline.predict(ticket)

        retrieved = pipeline.retriever.search_ticket(
            ticket
        )

        analysis = analyze_ticket(
            ticket,
            retrieved,
        )

        accepted = pipeline.assessor.select(
            ticket,
            retrieved,
        )

        routing = decide_routing_v3(
            ticket,
            analysis,
            retrieved,
            pipeline.assessor,
        )

        # Evaluation labels are accessed only
        # after prediction and retrieval.

        gold = record["gold"]

        gold_clear = gold["is_clear"]

        predicted_clear = prediction[
            "clarity"
        ]["is_clear"]

        relevant_ids = set(
            gold.get("relevant_source_ids", [])
        )

        retrieved_ids = {
            r.source_id
            for r in retrieved
        }

        accepted_ids = {
            r.source_id
            for r in accepted
        }

        routed_ids = {
            r.source_id
            for r in routing.get("evidence", [])
        }

        cited_ids = {
            c["id"]
            for c in prediction["citations"]
        }

        clarity_wrong = (
            gold_clear != predicted_clear
        )

        citation_wrong = (
            bool(relevant_ids)
            and not bool(
                relevant_ids & cited_ids
            )
        )

        report = {
            "ticket_id": ticket["ticket_id"],

            "subject": ticket["subject"],

            "description": ticket["description"],

            "attachments_text": ticket.get(
                "attachments_text"
            ),

            "gold_clear": gold_clear,

            "predicted_clear": predicted_clear,

            "clarity_wrong": clarity_wrong,

            "missing_information": prediction[
                "clarity"
            ]["missing_information"],

            "gold_module": gold.get("module"),

            "predicted_module": prediction[
                "classification"
            ]["module"],

            "visibility": prediction["visibility"],

            "requires_technical_team": prediction[
                "requires_technical_team"
            ],

            "expected_citations": sorted(
                relevant_ids
            ),

            "actual_citations": sorted(
                cited_ids
            ),

            "retrieved_sources": [
                source_details(
                    result,
                    ticket,
                    pipeline,
                )
                for result in retrieved
            ],

            "accepted_source_ids": sorted(
                accepted_ids
            ),

            "routed_source_ids": sorted(
                routed_ids
            ),

            "citation_wrong": citation_wrong,

            "confidence": prediction["confidence"],
        }

        if clarity_wrong:

            clarity_errors.append(report)

        if citation_wrong:

            if not (
                relevant_ids & retrieved_ids
            ):

                stage = "retrieval"

            elif not (
                relevant_ids & accepted_ids
            ):

                stage = "evidence_filtering"

            elif not (
                relevant_ids & routed_ids
            ):

                stage = "routing"

            elif not predicted_clear:

                stage = "clarification_gate"

            else:

                stage = "answer_selection"

            report["citation_failure_stage"] = (
                stage
            )

            failure_stages[stage] += 1

            citation_errors.append(report)

        reports.append(report)

    print("\n===== CLARITY FAILURES =====")

    for report in clarity_errors:

        print("\n" + "=" * 65)

        print(
            json.dumps({
                "ticket_id": report["ticket_id"],
                "subject": report["subject"],
                "description": report["description"],
                "attachments_text": (
                    report["attachments_text"]
                ),
                "expected_clear": (
                    report["gold_clear"]
                ),
                "predicted_clear": (
                    report["predicted_clear"]
                ),
                "missing_information": (
                    report["missing_information"]
                ),
            }, indent=2)
        )

    print("\n===== CITATION FAILURES =====")

    for report in citation_errors:

        print("\n" + "=" * 65)

        print(json.dumps(report, indent=2))

    summary = {
        "total_tickets": len(records),

        "clarity_errors": len(
            clarity_errors
        ),

        "citation_errors": len(
            citation_errors
        ),

        "citation_failure_stages": dict(
            failure_stages
        ),
    }

    print("\n===== ERROR SUMMARY =====")

    print(json.dumps(summary, indent=2))

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump({
            "summary": summary,
            "reports": reports,
        }, file, indent=2)

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
