import copy
import time

from .pipeline_v3 import PredictionPipelineV3

from .analysis import analyze_ticket

from .routing_v3 import decide_routing_v3

from .passage_retrieval import (
    PassageRetriever,
)

from .clarity_final import (
    assess_clarity_final,
)

from .module_answer import (
    build_module_grounded_answer,
)

from .schemas import (
    validate_ticket,
    validate_prediction,
)


class PredictionPipelineFinal(
    PredictionPipelineV3
):

    def __init__(
        self,
        improve_clarity=True,
        improve_citations=True,
    ):

        super().__init__()

        self.passage_retriever = (
            PassageRetriever()
        )

        self.improve_clarity = improve_clarity

        self.improve_citations = (
            improve_citations
        )

        self.stats = {
            "processed": 0,
            "clarity_changed": 0,
            "module_guidance_used": 0,
            "fallback": 0,
        }

    def predict(self, ticket):

        start = time.perf_counter()

        validate_ticket(ticket)

        baseline = super().predict(ticket)

        self.stats["processed"] += 1

        used_final = False

        try:

            results = self.retriever.search_ticket(
                ticket
            )

            baseline_analysis = analyze_ticket(
                ticket,
                results,
            )

            routing = decide_routing_v3(
                ticket,
                baseline_analysis,
                results,
                self.assessor,
            )

            analysis = copy.deepcopy(
                baseline_analysis
            )

            passages = (
                self.passage_retriever.search(
                    ticket,
                    top_k=3,
                )
            )

            if self.improve_clarity:

                analysis["clarity"] = (
                    assess_clarity_final(
                        ticket=ticket,

                        module=analysis[
                            "classification"
                        ]["module"],

                        solvable=analysis[
                            "solvable_by_ai"
                        ]["value"],

                        passages=passages,
                    )
                )

            # Preserve existing technical routing
            # and developer-only answer protections.
            answer_analysis = copy.deepcopy(
                analysis
            )

            if (
                routing["requires_technical_team"]
                and not baseline_analysis[
                    "clarity"
                ]["is_clear"]
            ):

                answer_analysis["clarity"] = (
                    baseline_analysis["clarity"]
                )

            answer = self.answer_builder.build(
                answer_analysis,
                routing,
            )

            if self.improve_citations:

                answer = build_module_grounded_answer(
                    analysis=answer_analysis,

                    routing=routing,

                    historical_answer=answer,

                    passages=passages,
                )

            prediction = {
                **baseline,
                **analysis,
                **answer,
            }

            validate_prediction(prediction)

            if (
                prediction["clarity"]["is_clear"]
                != baseline["clarity"]["is_clear"]
            ):

                self.stats[
                    "clarity_changed"
                ] += 1

            if any(
                citation.get("source_type")
                == "module_note"
                for citation in prediction[
                    "citations"
                ]
            ):

                self.stats[
                    "module_guidance_used"
                ] += 1

            used_final = True

        except Exception:

            prediction = baseline

            self.stats["fallback"] += 1

        prediction["telemetry"] = {
            "latency_ms": round(
                (
                    time.perf_counter() - start
                ) * 1000,
                4,
            ),

            "input_tokens": 0,

            "output_tokens": 0,

            "cost_usd": 0.0,

            "model": (
                "final-passage-rag"
                if used_final
                else "v3-fallback"
            ),
        }

        validate_prediction(prediction)

        return prediction
