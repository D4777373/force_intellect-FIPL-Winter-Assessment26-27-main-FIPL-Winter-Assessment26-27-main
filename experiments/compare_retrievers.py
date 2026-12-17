import json
import time

from collections import Counter

from solution.retrieval import BaselineRetriever
from solution.bm25 import BM25Retriever
from solution.semantic import SemanticRetriever
from solution.hybrid import HybridRetriever

from solution.pipeline import PredictionPipeline

from solution.evaluation import (
    load_gold_records,
    evaluate_file,
)

from solution.evidence import select_evidence


GOLD_PATH = "data/tickets/practice_tickets.json"


def retrieval_diagnostics(records, retriever):

    generated = []

    pipeline = PredictionPipeline(
        retriever=retriever
    )

    for record in records:

        ticket = record["input"]

        results = retriever.search_ticket(
            ticket
        )

        evidence = select_evidence(results)

        prediction = pipeline.predict(ticket)

        generated.append((
            results,
            evidence,
            prediction,
        ))

    eligible = 0
    retrieval_hits = 0
    evidence_hits = 0
    citation_hits = 0

    failures = Counter()

    for record, generated_case in zip(
        records, generated
    ):

        results, evidence, prediction = (
            generated_case
        )

        relevant = set(
            record["gold"]["relevant_source_ids"]
        )

        if not relevant:
            continue

        eligible += 1

        retrieved_ids = {
            item.source_id
            for item in results
        }

        evidence_ids = {
            item.source_id
            for item in evidence
        }

        citation_ids = {
            item["id"]
            for item in prediction["citations"]
        }

        retrieval_hit = bool(
            relevant & retrieved_ids
        )

        evidence_hit = bool(
            relevant & evidence_ids
        )

        citation_hit = bool(
            relevant & citation_ids
        )

        retrieval_hits += retrieval_hit
        evidence_hits += evidence_hit
        citation_hits += citation_hit

        if citation_hit:

            failures["correct_citation"] += 1

        elif not retrieval_hit:

            failures["retrieval_miss"] += 1

        elif not evidence_hit:

            failures["evidence_filter_miss"] += 1

        elif not prediction[
            "clarity"
        ]["is_clear"]:

            failures["clarity_gate"] += 1

        else:

            failures["answer_selection_miss"] += 1

    return {
        "eligible_tickets": eligible,
        "retrieval_hits": retrieval_hits,
        "evidence_hits": evidence_hits,
        "citation_hits": citation_hits,
        "retrieval_hit_rate": round(
            retrieval_hits / eligible, 4
        ) if eligible else 0.0,
        "evidence_hit_rate": round(
            evidence_hits / eligible, 4
        ) if eligible else 0.0,
        "citation_hit_rate": round(
            citation_hits / eligible, 4
        ) if eligible else 0.0,
        "failures": dict(failures),
    }


def main():

    records = load_gold_records(
        GOLD_PATH
    )

    start = time.perf_counter()

    semantic = SemanticRetriever()

    semantic_init = (
        time.perf_counter() - start
    )

    print(
        "Semantic initialization seconds:",
        round(semantic_init, 4)
    )

    lexical = BM25Retriever()

    retrievers = {
        "v0_jaccard": BaselineRetriever(),

        "v1_bm25": lexical,

        "v2_semantic": semantic,

        "v2_hybrid": HybridRetriever(
            lexical=lexical,
            semantic=semantic,
        ),
    }

    comparison = {}

    for name, retriever in retrievers.items():

        print("\n" + "=" * 70)

        print("VERSION:", name)

        pipeline = PredictionPipeline(
            retriever=retriever
        )

        result, diagnostics = evaluate_file(
            GOLD_PATH,
            f"experiments/{name}_metrics.json",
            pipeline=pipeline,
        )

        stages = retrieval_diagnostics(
            records,
            retriever
        )

        comparison[name] = {
            "official_metrics": result["metrics"],
            "retrieval_diagnostics": stages,
            "module_accuracy": diagnostics[
                "module_accuracy"
            ],
            "fallback_predictions": diagnostics[
                "fallback_predictions"
            ],
            "average_latency_ms": diagnostics[
                "average_latency_ms"
            ],
            "p95_latency_ms": diagnostics[
                "p95_latency_ms"
            ],
            "within_15_seconds_pct": diagnostics[
                "within_15_seconds_pct"
            ],
        }

        print(json.dumps(
            comparison[name],
            indent=2
        ))

    print("\n===== FINAL COMPARISON =====")

    names = list(comparison)

    print(
        f'{"Metric":32}'
        + "".join(
            f"{name:>16}"
            for name in names
        )
    )

    metric_names = comparison[
        names[0]
    ]["official_metrics"]

    for metric in metric_names:

        print(
            f"{metric:32}"
            + "".join(
                f'{comparison[name]["official_metrics"][metric]:16.4f}'
                for name in names
            )
        )

    for metric in (
        "retrieval_hit_rate",
        "evidence_hit_rate",
        "citation_hit_rate",
    ):

        print(
            f"{metric:32}"
            + "".join(
                f'{comparison[name]["retrieval_diagnostics"][metric]:16.4f}'
                for name in names
            )
        )

    with open(
        "experiments/retriever_comparison.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            comparison,
            file,
            indent=2
        )

    print("\nComparison results saved.")


if __name__ == "__main__":
    main()
