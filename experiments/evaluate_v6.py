import json
import time
import copy

from collections import Counter

from solution.clarity_v6 import (
    PolicyClarityAgent,
)

from solution.preprocessing import (
    build_ticket_query,
)

from solution.pipeline_v6 import (
    PredictionPipelineV6,
)

from solution.evaluation import evaluate_file


GOLD_PATH = "data/tickets/practice_tickets.json"


class CachedAgent:

    # Evaluation-only cache.
    # Reuse identical model decisions between
    # ablation runs, never gold labels.

    def __init__(self, agent):

        self.agent = agent
        self.model = agent.model
        self.cache = {}
        self.latencies = {}

    def extract(self, ticket):

        key = build_ticket_query(ticket)

        if key not in self.cache:

            start = time.perf_counter()

            result = self.agent.extract(ticket)

            self.latencies[key] = (
                time.perf_counter() - start
            ) * 1000

            if result[0] is not None:

                self.cache[key] = copy.deepcopy(
                    result
                )

            return result

        return copy.deepcopy(
            self.cache[key]
        )


def main():

    model = "qwen2.5:3b"

    print("Warming policy agent...", flush=True)

    warmup = PolicyClarityAgent(
        model=model,
        threads=8,
        timeout=120,
    )

    start = time.perf_counter()

    fields, usage = warmup.extract({
        "subject": "Invoice discrepancy",
        "description": (
            "The invoice total differs "
            "from the approved order total."
        ),
    })

    if fields is None:

        raise RuntimeError(
            "Policy agent warm-up failed"
        )

    print("Warm-up fields:", fields)

    print(
        "Warm-up seconds:",
        round(time.perf_counter() - start, 4)
    )

    results = {}

    for name, citations_enabled in [
        ("v6_clarity_only", False),
        ("v6_clarity_citations", True),
    ]:

        print("\n" + "=" * 60)

        print("VERSION:", name, flush=True)

        # Fresh real inference for both experiments.
        # Do not use the evaluation cache for
        # reporting actual latency measurements.
        pipeline = PredictionPipelineV6(
            model=model,
            threads=8,
            improve_citations=citations_enabled,
        )

        metrics, diagnostics = evaluate_file(
            GOLD_PATH,
            f"experiments/{name}_metrics.json",
            pipeline=pipeline,
        )

        results[name] = {
            "metrics": metrics["metrics"],
            "diagnostics": diagnostics,
            "agent_stats": pipeline.agent_stats,
        }

        print(json.dumps(
            results[name],
            indent=2,
        ), flush=True)

        with open(
            "experiments/v6_comparison.json",
            "w",
        ) as f:

            json.dump(results, f, indent=2)

    with open(
        "experiments/v3_evidence_metrics.json"
    ) as f:

        baseline = json.load(f)["metrics"]

    print("\n===== COMPANY METRICS =====")

    print(
        f'{"Metric":32}'
        f'{"V3":>10}'
        f'{"Clarity":>12}'
        f'{"Combined":>12}'
    )

    for key in baseline:

        print(
            f"{key:32}"
            f"{baseline[key]:10.4f}"
            f'{results["v6_clarity_only"]["metrics"][key]:12.4f}'
            f'{results["v6_clarity_citations"]["metrics"][key]:12.4f}'
        )

    print("\n===== DIAGNOSTICS =====")

    for name, data in results.items():

        print("\n", name)

        print(
            "Clarity confusion matrix:",
            data["diagnostics"][
                "clarity_confusion_matrix"
            ],
        )

        print(
            "Agent statistics:",
            data["agent_stats"],
        )

        print(
            "Citation hits:",
            data["diagnostics"]["citation_hits"],
        )

        print(
            "Module accuracy:",
            data["diagnostics"]["module_accuracy"],
        )

        print(
            "Within 15 seconds:",
            data["diagnostics"][
                "within_15_seconds_pct"
            ],
        )


if __name__ == "__main__":
    main()
