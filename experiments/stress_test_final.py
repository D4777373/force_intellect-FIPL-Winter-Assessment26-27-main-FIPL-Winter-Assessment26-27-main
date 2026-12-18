import json
import math
import random
import time

from statistics import mean, median

from solution.pipeline_final import (
    PredictionPipelineFinal,
)

from solution.schemas import (
    validate_ticket,
    validate_prediction,
)

from tests.test_pipeline import make_ticket


COUNT = 1000

SCENARIOS = [

    (
        "Finance",
        "The payment draft has no planned date."
    ),

    (
        "Inventory",
        "A returned tool still appears as overdue."
    ),

    (
        "Sales",
        "The customer copy does not display discount."
    ),

    (
        "Procurement",
        "The supplier order email address is outdated."
    ),

    (
        "Payroll",
        "The staff badge has no preferred name."
    ),

    (
        "Unknown",
        "Something is wrong with the system."
    ),

    (
        "Manual request",
        "Please arrange a training workshop."
    ),

    (
        "Technical issue",
        "Stock value run stopped INV-VAL-900."
    ),

    (
        "Incomplete information",
        "The upload failed. We do not have a sample."
    ),

    (
        "Unknown subsystem",
        "The external interface reports an unfamiliar error."
    ),
]

rng = random.Random(42)

pipeline = PredictionPipelineFinal()

latencies = []

seen = set()

fallbacks = 0

within_deadline = 0

start = time.perf_counter()

for i in range(COUNT):

    subject, description = rng.choice(
        SCENARIOS
    )

    ticket = make_ticket(
        description,
        subject=subject,
        ticket_id=f"T-{85000+i}",
    )

    validate_ticket(ticket)

    t0 = time.perf_counter()

    prediction = pipeline.predict(ticket)

    latency_ms = (
        time.perf_counter() - t0
    ) * 1000

    validate_prediction(prediction)

    assert (
        prediction["ticket_id"]
        == ticket["ticket_id"]
    )

    assert (
        prediction["ticket_id"]
        not in seen
    )

    seen.add(
        prediction["ticket_id"]
    )

    latencies.append(latency_ms)

    within_deadline += (
        latency_ms <= 15000
    )

    fallbacks += (
        prediction["telemetry"]["model"]
        == "v3-fallback"
    )

elapsed = time.perf_counter() - start

ordered = sorted(latencies)

result = {
    "input_tickets": COUNT,

    "output_predictions": len(seen),

    "schema_valid_predictions": len(seen),

    "fallback_predictions": fallbacks,

    "total_seconds": round(elapsed, 4),

    "average_latency_ms": round(
        mean(latencies), 4
    ),

    "median_latency_ms": round(
        median(latencies), 4
    ),

    "p95_latency_ms": round(
        ordered[
            math.ceil(COUNT * 0.95) - 1
        ],
        4,
    ),

    "maximum_latency_ms": round(
        max(latencies), 4
    ),

    "tickets_per_second": round(
        COUNT / elapsed, 4
    ),

    "within_15_seconds_pct": round(
        100 * within_deadline / COUNT,
        2,
    ),

    "pipeline_stats": pipeline.stats,
}

print(json.dumps(
    result,
    indent=2,
))

with open(
    "experiments/final_stress_results.json",
    "w",
) as file:

    json.dump(result, file, indent=2)

assert len(seen) == COUNT

assert within_deadline / COUNT >= 0.95
