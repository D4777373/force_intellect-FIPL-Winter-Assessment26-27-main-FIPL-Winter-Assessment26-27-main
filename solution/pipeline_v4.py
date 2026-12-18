import copy
import time

from .pipeline import make_fallback_prediction
from .pipeline_v3 import PredictionPipelineV3

from .analysis import analyze_ticket
from .routing_v3 import decide_routing_v3

from .answer_builder import (
    is_safe_public_solution,
)

from .rag_context import build_rag_context

from .rag_agent import (
    RAGAgent,
    MISSING_FIELDS,
)

from .schemas import (
    validate_ticket,
    validate_prediction,
)


class PredictionPipelineV4(PredictionPipelineV3):

    def __init__(
        self,
        model="qwen2.5:3b",
        threads=8,
        agent=None,
        use_rag=True,
    ):

        super().__init__()

        self.agent = (
            RAGAgent(
                model=model,
                threads=threads,
            )
            if agent is None
            else agent
        )

        self.use_rag = use_rag

        self.agent_stats = {
            "attempted": 0,
            "succeeded": 0,
            "failed": 0,
        }

    def predict(self, ticket):

        start = time.perf_counter()

        validate_ticket(ticket)

        usage = {
            "input_tokens": 0,
            "output_tokens": 0,
        }

        agent_used = False

        try:

            results = self.retriever.search_ticket(
                ticket
            )

            baseline_analysis = analyze_ticket(
                ticket,
                results,
            )

            baseline_routing = decide_routing_v3(
                ticket,
                baseline_analysis,
                results,
                self.assessor,
            )

            analysis = copy.deepcopy(
                baseline_analysis
            )

            routing = dict(
                baseline_routing
            )

            # Only safe, accepted historical sources
            # may be selected for a normal answer.

            allowed = {}

            if not routing["requires_technical_team"]:

                for item in routing.get("evidence", []):

                    if item.source_type != "ticket":
                        continue

                    if item.is_technical:
                        continue

                    candidate = (
                        self.answer_builder
                        .public_solutions
                        .get(item.source_id)
                    )

                    if is_safe_public_solution(
                        candidate
                    ):

                        allowed[item.source_id] = item

            # If exact-code evidence exists, do not
            # let the model choose a weaker nonexact
            # historical source.

            exact_ids = {
                item.source_id
                for item in routing.get("evidence", [])
                if self.assessor.assess(
                    ticket, item
                )["exact_code"]
            }

            if exact_ids:

                allowed = {
                    key: value
                    for key, value in allowed.items()
                    if key in exact_ids
                }

            context = build_rag_context(
                ticket,
                results if self.use_rag else [],
                self.retriever.documents,
            )

            visible_ids = {
                item["source_id"]
                for item in context["retrieved_sources"]
            }

            allowed = {
                key: value
                for key, value in allowed.items()
                if key in visible_ids
            }

            self.agent_stats["attempted"] += 1

            try:

                decision, usage = self.agent.analyze(
                    context,
                    list(allowed),
                )

                if decision is None:

                    raise ValueError(
                        "Invalid model decision."
                    )

                new_clarity = {
                    "is_clear": decision["is_clear"],

                    "missing_information": [],

                    "suggested_rewrite": None,
                }

                if not decision["is_clear"]:

                    new_clarity[
                        "missing_information"
                    ] = [
                        MISSING_FIELDS[key]
                        for key in decision[
                            "missing_information"
                        ]
                    ]

                    new_clarity["suggested_rewrite"] = (
                        "In [ERP screen or process], "
                        "I attempted [action], expected "
                        "[result], but observed [problem]."
                    )

                analysis["clarity"] = new_clarity

                analysis["classification"] = {
                    "module": decision["module"]
                }

                selected_id = decision[
                    "selected_source_id"
                ]

                if (
                    selected_id in allowed
                    and decision["is_clear"]
                    and routing["visibility"] == "direct"
                    and not routing[
                        "requires_technical_team"
                    ]
                    and not routing.get(
                        "conflicting_evidence", False
                    )
                ):

                    routing["evidence"] = [
                        allowed[selected_id]
                    ]

                agent_used = True

                self.agent_stats["succeeded"] += 1

            except Exception:

                # Model failures cannot interrupt
                # ticket processing.

                self.agent_stats["failed"] += 1

                analysis = baseline_analysis
                routing = baseline_routing

            # Prevent newly accepted clarity from
            # automatically releasing a specific
            # private repair that V3 withheld.

            if (
                routing["requires_technical_team"]
                and not baseline_analysis[
                    "clarity"
                ]["is_clear"]
            ):

                answer_analysis = {
                    **analysis,
                    "clarity": baseline_analysis[
                        "clarity"
                    ],
                }

            else:

                answer_analysis = analysis

            answer = self.answer_builder.build(
                answer_analysis,
                routing,
            )

            prediction = {
                **analysis,
                **answer,
                "ticket_id": ticket["ticket_id"],
            }

        except Exception:

            prediction = make_fallback_prediction(
                ticket["ticket_id"]
            )

            agent_used = False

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
                f"v4-rag:{self.agent.model}"
                if agent_used and self.use_rag
                else (
                    f"v4-llm:{self.agent.model}"
                    if agent_used
                    else "v3-fallback"
                )
            ),
        }

        try:

            validate_prediction(prediction)

        except Exception:

            telemetry = prediction["telemetry"]

            prediction = make_fallback_prediction(
                ticket["ticket_id"]
            )

            prediction["telemetry"] = {
                **telemetry,
                "model": "v3-fallback",
            }

            validate_prediction(prediction)

        return prediction
