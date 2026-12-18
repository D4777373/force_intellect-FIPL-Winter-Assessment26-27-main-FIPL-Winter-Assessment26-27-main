import json

from solution.pipeline_final import (
    PredictionPipelineFinal,
)

from solution.pipeline_contextual import (
    PredictionPipelineContextual,
)

from solution.evaluation import evaluate_file

from solution.schemas import (
    validate_metrics,
    validate_prediction,
)

from tests.test_pipeline import make_ticket


baseline = PredictionPipelineFinal()

pipeline = PredictionPipelineContextual()


CASES = [
    (
        "Our workshop equipment was handed back "
        "but the lending record remains overdue.",
        True,
        "MOD-INVENTORY",
        "hand-back",
    ),
    (
        "Please arrange a training workshop "
        "for warehouse employees.",
        False,
        None,
        None,
    ),
    (
        "The existing sales dashboard displays "
        "incorrect revenue totals.",
        True,
        None,
        None,
    ),
    (
        "Please build a new dashboard for "
        "tracking supplier performance.",
        False,
        None,
        None,
    ),
    (
        "The customer invoice printout excludes "
        "the reduction in price we agreed.",
        True,
        "MOD-SALES",
        "show discount",
    ),
    (
        "The scientific measuring device cannot "
        "synchronize with its optical sensor.",
        None,
        None,
        None,
    ),
    (
        "The remarks disappear from the right "
        "edge of the printed expense voucher.",
        True,
        "MOD-FINANCE",
        "wide voucher layout",
    ),
    (
        "Purchase documents are emailed to a "
        "vendor employee who has left the company.",
        True,
        "MOD-PROCUREMENT",
        "order email",
    ),
    (
        "Comparing supplier prices is misleading "
        "because their carton quantities differ.",
        True,
        "MOD-PROCUREMENT",
        "quoted pack",
    ),
]


def correct(prediction, expected, source, phrase):

    if expected is not None:

        if (
            prediction["solvable_by_ai"]["value"]
            != expected
        ):

            return False

    citations = {
        c["id"]
        for c in prediction["citations"]
    }

    if source is None:

        # These cases have no expected applicable
        # knowledge source. Do not reward irrelevant
        # citations merely because intent is correct.
        return not citations

    return (
        source in citations
        and phrase.casefold() in json.dumps(
            prediction["solution"]
        ).casefold()
    )


# Warm up using a separate generic ticket.

print("========== MODEL WARM-UP ==========")

warm_ticket = make_ticket(
    "A payroll document is published but "
    "the employee cannot locate the correct year."
)

warm_candidates = pipeline.retriever.search(
    warm_ticket,
    top_k=3,
)

previous_timeout = pipeline.agent.timeout

try:

    pipeline.agent.timeout = 120

    decision, usage = pipeline.agent.assess(
        warm_ticket,
        warm_candidates,
    )

    print("Warm-up decision:", decision)
    print("Warm-up status:", pipeline.agent.last_status)
    print("Warm-up tokens:", usage)

finally:

    pipeline.agent.timeout = previous_timeout

pipeline.agent.stats.clear()


print("\n========== CONTEXTUAL LANGUAGE TESTS ==========")

rows = []

for i, case in enumerate(CASES, start=1):

    text, expected, source, phrase = case

    ticket = make_ticket(
        text,
        ticket_id=f"T-{87000+i}",
    )

    before = baseline.predict(ticket)

    after = pipeline.predict(ticket)

    validate_prediction(after)

    # Security-sensitive fields must remain
    # unchanged in this experimental pipeline.

    assert (
        after["requires_technical_team"]
        == before["requires_technical_team"]
    )

    assert (
        after["technical_solution"]
        == before["technical_solution"]
    )

    assert after["clarity"] == before["clarity"]

    if before["citations"]:

        assert (
            after["citations"]
            == before["citations"]
        )

    row = {
        "description": text,

        "baseline_correct": correct(
            before,
            expected,
            source,
            phrase,
        ),

        "contextual_correct": correct(
            after,
            expected,
            source,
            phrase,
        ),

        "baseline_solvability":
            before["solvable_by_ai"],

        "contextual_solvability":
            after["solvable_by_ai"],

        "expected_source": source,

        "actual_citations":
            after["citations"],

        "solution": after["solution"],

        "telemetry": after["telemetry"],
    }

    rows.append(row)

    print(json.dumps(row, indent=2))


language_summary = {
    "total_cases": len(rows),

    "baseline_correct": sum(
        r["baseline_correct"]
        for r in rows
    ),

    "contextual_correct": sum(
        r["contextual_correct"]
        for r in rows
    ),

    "pipeline_stats": dict(pipeline.stats),

    "agent_stats": dict(pipeline.agent.stats),
}

print("\n========== LANGUAGE SUMMARY ==========")

print(json.dumps(
    language_summary,
    indent=2,
))

with open(
    "experiments/contextual_language_results.json",
    "w",
) as f:

    json.dump({
        "summary": language_summary,
        "results": rows,
    }, f, indent=2)


print("\n========== COMPANY EVALUATION ==========")

pipeline.stats.clear()
pipeline.agent.stats.clear()

result, diagnostics = evaluate_file(
    "data/tickets/practice_tickets.json",

    "experiments/contextual_metrics.json",

    pipeline=pipeline,
)

validate_metrics(result)

with open(
    "experiments/final_combined_metrics.json"
) as f:

    reference = json.load(f)["metrics"]

current = result["metrics"]

print("\n========== METRIC COMPARISON ==========")

for key, old in reference.items():

    new = current[key]

    print(
        key,
        "| reference:", old,
        "| contextual:", new,
        "| change:", round(new-old, 4),
    )

report = {
    "official_metrics": current,
    "diagnostics": diagnostics,
    "pipeline_stats": dict(pipeline.stats),
    "agent_stats": dict(pipeline.agent.stats),
}

print(json.dumps(report, indent=2))

with open(
    "experiments/contextual_diagnostics.json",
    "w",
) as f:

    json.dump(report, f, indent=2)


# Never promote a candidate with worse
# practice-set metrics.

for key in [
    "solvability_accuracy",
    "clarity_f1",
    "technical_routing_f1",
    "citation_hit_rate",
]:

    assert current[key] >= reference[key], key

assert (
    current["avg_cost_usd_per_ticket"]
    <= reference["avg_cost_usd_per_ticket"]
)

assert diagnostics["within_15_seconds_pct"] >= 95


# Compare against the verified contextual checkpoint.
# Release policy: prioritize applicable guidance.
# Historical best citation coverage remains 0.8667.

assert current["citation_hit_rate"] >= 0.8, (
    "Citation rate regressed below deterministic reference"
)

if current["citation_hit_rate"] < 0.8667:
    print(
        "WARNING: Citation coverage below historical best. "
        "Review answer applicability before release."
    )

print("Minimum release citation threshold: PASSED")

print("\nCompany metric checks: PASSED")
