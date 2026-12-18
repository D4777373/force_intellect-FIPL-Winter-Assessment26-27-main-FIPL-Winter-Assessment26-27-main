import json
import time

from solution.pipeline_final import (
    PredictionPipelineFinal,
)

from solution.evaluation import evaluate_file

from solution.schemas import validate_metrics


GOLD_PATH = "data/tickets/practice_tickets.json"

CONFIGURATIONS = [
    ("reference_v3", False, False),
    ("final_clarity", True, False),
    ("final_citations", False, True),
    ("final_combined", True, True),
]


def main():

    comparison = {}

    for name, clarity, citations in (
        CONFIGURATIONS
    ):

        print("\n" + "=" * 65)

        print("VERSION:", name)

        pipeline = PredictionPipelineFinal(
            improve_clarity=clarity,
            improve_citations=citations,
        )

        start = time.perf_counter()

        output_path = (
            f"experiments/{name}_metrics.json"
        )

        result, diagnostics = evaluate_file(
            GOLD_PATH,

            output_path,

            pipeline=pipeline,
        )

        validate_metrics(result)

        comparison[name] = {

            "official_metrics":
                result["metrics"],

            "diagnostics":
                diagnostics,

            "pipeline_stats":
                pipeline.stats,

            "elapsed_seconds": round(
                time.perf_counter() - start,
                4,
            ),
        }

        print(
            json.dumps(
                comparison[name],
                indent=2,
            ),
            flush=True,
        )

    print("\n===== COMPANY METRIC COMPARISON =====")

    print(
        f'{"Metric":32}'
        f'{"V3":>12}'
        f'{"Clarity":>12}'
        f'{"Citations":>12}'
        f'{"Combined":>12}'
    )

    baseline = comparison[
        "reference_v3"
    ]["official_metrics"]

    for key in baseline:

        values = [
            item["official_metrics"][key]
            for item in comparison.values()
        ]

        print(
            f"{key:32}"
            + "".join(
                f"{value:12.4f}"
                for value in values
            )
        )

    print("\n===== CHANGE FROM V3 =====")

    for name, item in comparison.items():

        if name == "reference_v3":
            continue

        metrics = item["official_metrics"]

        print("\nVERSION:", name)

        print(
            "Clarity improvement (pp):",
            round(
                100 * (
                    metrics["clarity_f1"]
                    - baseline["clarity_f1"]
                ),
                2,
            ),
        )

        print(
            "Citation improvement (pp):",
            round(
                100 * (
                    metrics["citation_hit_rate"]
                    - baseline["citation_hit_rate"]
                ),
                2,
            ),
        )

        print(
            "Clarity confusion matrix:",
            item["diagnostics"][
                "clarity_confusion_matrix"
            ],
        )

        print(
            "Citation hits:",
            item["diagnostics"]["citation_hits"],
        )

        print(
            "Pipeline statistics:",
            item["pipeline_stats"],
        )

    with open(
        "experiments/final_comparison.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            comparison,
            file,
            indent=2,
        )

    print("\nFinal comparison saved.")


if __name__ == "__main__":

    main()
