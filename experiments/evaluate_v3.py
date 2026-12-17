import json
from collections import Counter

from solution.pipeline_v3 import (
    PredictionPipelineV3,
)

from solution.evaluation import (
    evaluate_file,
    load_gold_records,
)

from solution.routing_v3 import (
    decide_routing_v3,
)

from solution.analysis import analyze_ticket


GOLD_PATH = "data/tickets/practice_tickets.json"


def main():

    pipeline = PredictionPipelineV3()

    result, diagnostics = evaluate_file(
        GOLD_PATH,
        "experiments/v3_evidence_metrics.json",
        pipeline=pipeline,
    )

    print("===== V3 OFFICIAL METRICS =====")
    print(json.dumps(result, indent=2))

    print("\n===== V3 DIAGNOSTICS =====")
    print(json.dumps(diagnostics, indent=2))

    records = load_gold_records(
        GOLD_PATH
    )

    generated = []

    for record in records:

        ticket = record["input"]

        results = pipeline.retriever.search_ticket(
            ticket
        )

        evidence = pipeline.assessor.select(
            ticket,
            results
        )

        analysis = analyze_ticket(
            ticket,
            results
        )

        routing = decide_routing_v3(
            ticket,
            analysis,
            results,
            pipeline.assessor,
        )

        prediction = pipeline.predict(
            ticket
        )

        generated.append((
            results,
            evidence,
            routing,
            prediction,
        ))

    eligible = 0
    retrieved = 0
    accepted = 0
    cited = 0

    failures = Counter()

    for record, case in zip(
        records,
        generated
    ):

        results, evidence, routing, prediction = case

        relevant = set(
            record["gold"]["relevant_source_ids"]
        )

        if not relevant:
            continue

        eligible += 1

        retrieval_hit = bool(
            relevant & {
                item.source_id
                for item in results
            }
        )

        evidence_hit = bool(
            relevant & {
                item.source_id
                for item in evidence
            }
        )

        citation_hit = bool(
            relevant & {
                item["id"]
                for item in prediction["citations"]
            }
        )

        retrieved += retrieval_hit
        accepted += evidence_hit
        cited += citation_hit

        if citation_hit:

            reason = "correct_citation"

        elif not retrieval_hit:

            reason = "retrieval_miss"

        elif not evidence_hit:

            reason = "evidence_filter_miss"

        elif routing["visibility"] == "manual":

            reason = "manual_gate"

        elif not prediction[
            "clarity"
        ]["is_clear"]:

            reason = "clarity_gate"

        else:

            reason = "answer_selection_miss"

        failures[reason] += 1

    stages = {
        "eligible_tickets": eligible,
        "retrieval_hits": retrieved,
        "evidence_hits": accepted,
        "citation_hits": cited,
        "failure_breakdown": dict(failures),
    }

    print("\n===== V3 EVIDENCE FUNNEL =====")

    print(json.dumps(
        stages,
        indent=2
    ))

    with open(
        "experiments/v3_diagnostics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "diagnostics": diagnostics,
                "evidence_stages": stages,
            },
            file,
            indent=2,
        )

    with open(
        "experiments/v0_metrics.json"
    ) as file:

        baseline = json.load(file)["metrics"]

    current = result["metrics"]

    print("\n===== V0 VS V3 =====")

    print(
        f'{"Metric":32}'
        f'{"V0":>10}'
        f'{"V3":>10}'
        f'{"Change":>10}'
    )

    for key, value in baseline.items():

        print(
            f"{key:32}"
            f"{value:10.4f}"
            f"{current[key]:10.4f}"
            f"{current[key]-value:+10.4f}"
        )


if __name__ == "__main__":
    main()
