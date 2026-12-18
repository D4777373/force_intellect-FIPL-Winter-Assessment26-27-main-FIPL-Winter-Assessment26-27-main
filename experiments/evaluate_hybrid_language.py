import json

from solution.pipeline_final import (
    PredictionPipelineFinal,
)

from solution.pipeline_hybrid_final import (
    PredictionPipelineHybridFinal,
)

from solution.schemas import validate_prediction

from tests.test_pipeline import make_ticket


# Synthetic evaluation cases.
# These are not part of production retrieval.

CASES = [
    (
        "The remarks disappear from the right "
        "edge of the printed expense voucher.",
        "MOD-FINANCE",
        "wide voucher layout",
    ),
    (
        "The buying document is emailed to a "
        "vendor employee who has left the company.",
        "MOD-PROCUREMENT",
        "order email",
    ),
    (
        "The name an employee prefers to use "
        "is absent from their identification badge.",
        "MOD-HR_PAYROLL",
        "badge name",
    ),
    (
        "Reusable workshop equipment was handed "
        "back but its lending record remains overdue.",
        "MOD-INVENTORY",
        "hand-back",
    ),
    (
        "The customer invoice printout excludes "
        "the reduction in price we granted.",
        "MOD-SALES",
        "show discount",
    ),
    (
        "Comparing supplier prices is misleading "
        "because their carton quantities differ.",
        "MOD-PROCUREMENT",
        "quoted pack",
    ),
    (
        "I cannot locate my published salary "
        "statement from the previous calendar year.",
        "MOD-HR_PAYROLL",
        "right year",
    ),
    (
        "The scientific calibration instrument "
        "cannot synchronize its optical sensor.",
        None,
        None,
    ),
    (
        "Our mobile phone battery is swollen "
        "and will not charge.",
        None,
        None,
    ),
]


def applicable(prediction, source_id, phrase):

    citations = {
        c["id"]
        for c in prediction["citations"]
    }

    if source_id is None:

        return not citations

    solution = json.dumps(
        prediction["solution"]
    ).casefold()

    return (
        source_id in citations
        and phrase.casefold() in solution
    )


baseline = PredictionPipelineFinal()

hybrid = PredictionPipelineHybridFinal(
    semantic_threshold=0.35,
)

results = []

for i, (text, source, phrase) in enumerate(
    CASES,
    start=1,
):

    ticket = make_ticket(
        text,
        subject="Support request",
        ticket_id=f"T-{86000 + i}",
    )

    original = baseline.predict(ticket)

    enhanced = hybrid.predict(ticket)

    validate_prediction(original)

    validate_prediction(enhanced)

    # Important fields must remain unchanged.

    for field in [
        "clarity",
        "solvable_by_ai",
        "classification",
        "requires_technical_team",
        "visibility",
        "technical_solution",
    ]:

        assert original[field] == enhanced[field], field

    if original["citations"]:

        assert (
            original["citations"]
            == enhanced["citations"]
        )

    baseline_correct = applicable(
        original, source, phrase
    )

    hybrid_correct = applicable(
        enhanced, source, phrase
    )

    result = {
        "ticket_id": ticket["ticket_id"],

        "description": text,

        "expected_source": source,

        "baseline_correct": baseline_correct,

        "hybrid_correct": hybrid_correct,

        "baseline_citations": original["citations"],

        "hybrid_citations": enhanced["citations"],

        "hybrid_solution": enhanced["solution"],

        "hybrid_model": enhanced[
            "telemetry"
        ]["model"],

        "latency_ms": enhanced[
            "telemetry"
        ]["latency_ms"],
    }

    results.append(result)

    print("\n" + "=" * 60)

    print(json.dumps(result, indent=2))


summary = {
    "total_cases": len(CASES),

    "baseline_correct": sum(
        r["baseline_correct"]
        for r in results
    ),

    "hybrid_correct": sum(
        r["hybrid_correct"]
        for r in results
    ),

    "hybrid_stats": hybrid.stats,

    "verifier_stats": dict(
        hybrid.verifier.stats
    ),

    "within_15_seconds": sum(
        r["latency_ms"] <= 15000
        for r in results
    ),
}

print("\n========== LANGUAGE QUALITY RESULTS ==========")

print(json.dumps(summary, indent=2))

with open(
    "experiments/hybrid_language_results.json",
    "w",
) as f:

    json.dump({
        "summary": summary,
        "results": results,
    }, f, indent=2)
