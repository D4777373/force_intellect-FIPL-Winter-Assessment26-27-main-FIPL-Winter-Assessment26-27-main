import json
import subprocess
import time
import math

from statistics import mean

from solution.compact_agent import CompactAgent
from solution.pipeline_v5 import PredictionPipelineV5
from solution.evaluation import evaluate_file


MODELS = [
    "qwen2.5:1.5b",
    "qwen2.5:3b",
]

GOLD_PATH = "data/tickets/practice_tickets.json"

COMPARISON_PATH = "experiments/v5_comparison.json"


class MeasuredPipeline(PredictionPipelineV5):

    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        self.measurements = []

    def predict(self, ticket):

        start = time.perf_counter()

        prediction = super().predict(ticket)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        telemetry = prediction["telemetry"]

        self.measurements.append({
            "ticket_id": ticket["ticket_id"],
            "model": telemetry["model"],
            "latency_ms": elapsed_ms,
            "input_tokens": telemetry["input_tokens"],
            "output_tokens": telemetry["output_tokens"],
        })

        print(
            ticket["ticket_id"],
            "| model:", telemetry["model"],
            "| latency_ms:", round(elapsed_ms, 2),
            "| clear:", prediction["clarity"]["is_clear"],
            "| module:", prediction["classification"]["module"],
            flush=True,
        )

        return prediction


def stop_model(model):

    try:

        subprocess.run(
            ["ollama", "stop", model],
            check=False,
            timeout=30,
            capture_output=True,
        )

    except Exception:

        print("Model cleanup unsuccessful:", model)


def warmup_model(model):

    agent = CompactAgent(
        model=model,
        threads=8,
        timeout=120,
    )

    start = time.perf_counter()

    decision, usage = agent.analyze({
        "ticket_text": (
            "Warehouse stock does not match "
            "the physical inventory count."
        )
    })

    elapsed = time.perf_counter() - start

    if decision is None:

        raise RuntimeError(
            "Model returned invalid warm-up response."
        )

    print("Warm-up decision:", decision)

    print(
        "Warm-up seconds:",
        round(elapsed, 4),
        flush=True,
    )

    return {
        "seconds": round(elapsed, 4),
        "usage": usage,
    }


def summarize_measurements(measurements):

    n = len(measurements)

    latencies = sorted(
        item["latency_ms"]
        for item in measurements
    )

    llm_predictions = sum(
        item["model"].startswith("v5-compact:")
        for item in measurements
    )

    successful_within_deadline = sum(
        item["model"].startswith("v5-compact:")
        and item["latency_ms"] <= 15000
        for item in measurements
    )

    return {
        "total_predictions": n,

        "actual_llm_predictions": llm_predictions,

        "non_llm_predictions": n - llm_predictions,

        "llm_usage_pct": round(
            100 * llm_predictions / n,
            2,
        ) if n else 0.0,

        "average_end_to_end_ms": round(
            mean(latencies), 4
        ) if n else 0.0,

        "p95_end_to_end_ms": round(
            latencies[math.ceil(0.95 * n) - 1],
            4,
        ) if n else 0.0,

        "maximum_end_to_end_ms": round(
            max(latencies), 4
        ) if n else 0.0,

        "within_15_seconds_pct": round(
            100 * sum(
                x <= 15000 for x in latencies
            ) / n,
            2,
        ) if n else 0.0,

        "llm_predictions_within_15_seconds_pct": round(
            100 * successful_within_deadline / n,
            2,
        ) if n else 0.0,

        "reported_input_tokens": sum(
            item["input_tokens"]
            for item in measurements
        ),

        "reported_output_tokens": sum(
            item["output_tokens"]
            for item in measurements
        ),
    }


def save_comparison(comparison):

    with open(
        COMPARISON_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            comparison,
            file,
            indent=2,
        )


def main():

    comparison = {}

    for model in MODELS:

        print("\n" + "=" * 70)
        print("EVALUATING MODEL:", model)

        name = (
            "v5_compact_1_5b"
            if model.endswith("1.5b")
            else "v5_compact_3b"
        )

        # Use the same lifecycle for both models.
        stop_model(model)

        try:

            warmup = warmup_model(model)

            pipeline = MeasuredPipeline(
                model=model,
                threads=8,
            )

            start = time.perf_counter()

            result, diagnostics = evaluate_file(
                GOLD_PATH,
                f"experiments/{name}_metrics.json",
                pipeline=pipeline,
            )

            measurements = summarize_measurements(
                pipeline.measurements
            )

            comparison[name] = {
                "status": "completed",
                "model": model,
                "warmup": warmup,
                "official_metrics": result["metrics"],
                "diagnostics": diagnostics,
                "agent_stats": pipeline.agent_stats,
                "measurements": measurements,
                "evaluation_seconds": round(
                    time.perf_counter() - start,
                    4,
                ),
            }

            print("\n===== MODEL RESULTS =====")

            print(
                json.dumps(
                    comparison[name],
                    indent=2,
                ),
                flush=True,
            )

        except Exception as exc:

            comparison[name] = {
                "status": "failed",
                "model": model,
                "error_type": type(exc).__name__,
            }

            print(
                "Evaluation failed:",
                type(exc).__name__,
                flush=True,
            )

        finally:

            save_comparison(comparison)

            stop_model(model)

    with open(
        "experiments/v3_evidence_metrics.json",
        encoding="utf-8",
    ) as file:

        baseline = json.load(file)["metrics"]

    completed = {
        name: item
        for name, item in comparison.items()
        if item["status"] == "completed"
    }

    print("\n===== V3 VS V5 COMPARISON =====")

    print(
        f'{"Metric":32}'
        f'{"V3":>12}'
        + "".join(
            f"{name:>20}"
            for name in completed
        )
    )

    for metric, value in baseline.items():

        print(
            f"{metric:32}"
            f"{value:12.4f}"
            + "".join(
                f'{item["official_metrics"][metric]:20.4f}'
                for item in completed.values()
            )
        )

    print("\n===== LLM USAGE AND LATENCY =====")

    for name, item in completed.items():

        print("\nVersion:", name)

        print(
            "Module accuracy:",
            item["diagnostics"]["module_accuracy"],
        )

        print(
            "Agent statistics:",
            item["agent_stats"],
        )

        print(json.dumps(
            item["measurements"],
            indent=2,
        ))

    save_comparison(comparison)

    print("\nResults saved:", COMPARISON_PATH)

    if len(completed) != len(MODELS):

        raise SystemExit(
            "One or more model evaluations failed."
        )


if __name__ == "__main__":

    main()
