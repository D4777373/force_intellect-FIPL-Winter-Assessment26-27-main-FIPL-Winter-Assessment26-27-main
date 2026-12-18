import copy
import time

from .pipeline_v3 import PredictionPipelineV3

from .analysis import analyze_ticket

from .routing_v3 import decide_routing_v3

from .clarity_v6 import (
    PolicyClarityAgent,
    decide_clarity,
)

from .schemas import (
    validate_ticket,
    validate_prediction,
)


class PredictionPipelineV6(PredictionPipelineV3):

    def __init__(
        self,
        model="qwen2.5:3b",
        threads=8,
        agent=None,
        improve_citations=False,
    ):

        super().__init__()

        self.agent = (
            PolicyClarityAgent(
                model=model,
                threads=threads,
            )
            if agent is None
            else agent
        )

        self.improve_citations = improve_citations

        self.agent_stats = {
            "attempted": 0,
            "succeeded": 0,
            "failed": 0,
        }

    def predict(self, ticket):

        start = time.perf_counter()

        validate_ticket(ticket)

        baseline = super().predict(ticket)

        prediction = copy.deepcopy(baseline)

        usage = {
            "input_tokens": 0,
            "output_tokens": 0,
        }

        used_agent = False

        try:

            results = self.retriever.search_ticket(
                ticket
            )

            base_analysis = analyze_ticket(
                ticket,
                results,
            )

            routing = decide_routing_v3(
                ticket,
                base_analysis,
                results,
                self.assessor,
            )

            analysis = copy.deepcopy(
                base_analysis
            )

            self.agent_stats["attempted"] += 1

            fields, usage = self.agent.extract(ticket)

            if fields is None:

                raise ValueError(
                    "Invalid or unavailable extraction"
                )

            analysis["clarity"] = decide_clarity(
                ticket,
                fields,
            )

            analysis["classification"] = {
                "module": fields["module"]
            }

            # The agent cannot downgrade existing
            # V3 technical restrictions.
            answer_analysis = copy.deepcopy(
                analysis
            )

            if (
                routing["requires_technical_team"]
                and not base_analysis[
                    "clarity"
                ]["is_clear"]
            ):

                answer_analysis["clarity"] = (
                    base_analysis["clarity"]
                )

            answer = self.answer_builder.build(
                answer_analysis,
                routing,
            )

            if self.improve_citations:

                from .citation_v6 import (
                    improve_grounded_answer,
                )

                answer = improve_grounded_answer(
                    ticket=ticket,
                    analysis=answer_analysis,
                    routing=routing,
                    answer=answer,
                    retriever=self.retriever,
                    assessor=self.assessor,
                    answer_builder=self.answer_builder,
                )

            prediction = {
                **baseline,
                **analysis,
                **answer,
            }

            validate_prediction(prediction)

            used_agent = True

            self.agent_stats["succeeded"] += 1

        except Exception:

            self.agent_stats["failed"] += 1

            prediction = baseline

        prediction["telemetry"] = {
            "latency_ms": round(
                (
                    time.perf_counter() - start
                ) * 1000,
                4,
            ),
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "cost_usd": 0.0,
            "model": (
                f"v6-policy:{self.agent.model}"
                if used_agent
                else "v3-fallback"
            ),
        }

        validate_prediction(prediction)

        return prediction
