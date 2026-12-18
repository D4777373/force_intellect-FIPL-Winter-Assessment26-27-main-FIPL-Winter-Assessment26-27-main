from .pipeline_v4 import PredictionPipelineV4
from .compact_agent import CompactAgent

from .preprocessing import build_ticket_query
from .analysis import analyze_ticket

from .schemas import validate_prediction


class PredictionPipelineV5(PredictionPipelineV4):

    def __init__(
        self,
        model="qwen2.5:1.5b",
        threads=8,
        agent=None,
    ):

        agent = (
            CompactAgent(
                model=model,
                threads=threads,
                timeout=12,
            )
            if agent is None
            else agent
        )

        super().__init__(
            model=model,
            threads=threads,
            agent=agent,
            use_rag=False,
        )

    def predict(self, ticket):

        prediction = super().predict(ticket)

        model_label = prediction[
            "telemetry"
        ]["model"]

        if model_label.startswith("v4-llm:"):

            prediction[
                "telemetry"
            ]["model"] = (
                f"v5-compact:{self.agent.model}"
            )

            if not prediction[
                "clarity"
            ]["is_clear"]:

                baseline = analyze_ticket(
                    ticket,
                    self.retriever.search_ticket(
                        ticket
                    ),
                )

                baseline_clarity = baseline[
                    "clarity"
                ]

                # Retain more informative missing
                # information when V3 agrees that
                # the ticket is unclear.

                if (
                    not baseline_clarity[
                        "is_clear"
                    ]
                    and baseline_clarity[
                        "missing_information"
                    ]
                ):

                    prediction["clarity"] = (
                        baseline_clarity
                    )

        validate_prediction(prediction)

        return prediction
