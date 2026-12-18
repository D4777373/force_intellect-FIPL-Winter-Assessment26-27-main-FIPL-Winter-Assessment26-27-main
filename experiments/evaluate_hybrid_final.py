import json
import time

from solution.pipeline_hybrid_final import (
    PredictionPipelineHybridFinal,
)

from solution.evaluation import evaluate_file

from solution.schemas import validate_metrics


start = time.perf_counter()

pipeline = PredictionPipelineHybridFinal()

print(
    "Initialization seconds:",
    round(time.perf_counter() - start, 4),
)

result, diagnostics = evaluate_file(
    "data/tickets/practice_tickets.json",
    "experiments/hybrid_final_metrics.json",
    pipeline=pipeline,
)

validate_metrics(result)

with open(
    "experiments/final_combined_metrics.json"
) as f:

    baseline = json.load(f)["metrics"]

current = result["metrics"]

print("\n========== METRIC COMPARISON ==========")

for name, previous in baseline.items():

    print(
        name,
        "| baseline:", previous,
        "| hybrid:", current[name],
        "| difference:",
        round(current[name] - previous, 4),
    )

print("\n========== HYBRID STATISTICS ==========")

print(json.dumps(
    pipeline.stats,
    indent=2,
))

print("\n========== DIAGNOSTICS ==========")

print(json.dumps(
    diagnostics,
    indent=2,
))

with open(
    "experiments/hybrid_final_diagnostics.json",
    "w",
) as f:

    json.dump({
        "metrics": current,
        "diagnostics": diagnostics,
        "stats": pipeline.stats,
    }, f, indent=2)

# Existing protected metrics must not regress.

for metric in [
    "solvability_accuracy",
    "clarity_f1",
    "technical_routing_f1",
]:

    assert current[metric] == baseline[metric]

assert (
    current["citation_hit_rate"]
    >= baseline["citation_hit_rate"]
)

assert (
    diagnostics["within_15_seconds_pct"]
    >= 95
)

print("\nHybrid metric regression checks: PASSED")
