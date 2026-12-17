import time

from .analysis import analyze_ticket
from .retrieval import BaselineRetriever
from .routing import decide_routing
from .answer_builder import AnswerBuilder
from .schemas import (
    validate_ticket,
    validate_prediction,
)
from .config import MODEL_NAME


def make_fallback_prediction(ticket_id):
    """
    Conservative manual-review prediction.

    Do not expose exceptions, internal paths,
    stack traces or restricted knowledge.
    """

    return {
        "ticket_id": ticket_id,

        "solvable_by_ai": {
            "value": False,
            "confidence": 0.0,
            "reason": (
                "Automated processing could not "
                "be completed. Manual review is required."
            ),
        },

        "clarity": {
            "is_clear": False,
            "missing_information": [
                "Manual assessment required"
            ],
            "suggested_rewrite": (
                "Please provide the affected screen, "
                "attempted action and observed problem."
            ),
        },

        "classification": {
            "module": "other"
        },

        "requires_technical_team": False,

        "visibility": "manual",

        "solution": None,

        "technical_solution": None,

        "citations": [],

        "similar_ticket_ids": [],

        "confidence": 0.0,
    }


class PredictionPipeline:

    def __init__(
        self,
        retriever=None,
        answer_builder=None
    ):

        self.retriever = (
            BaselineRetriever()
            if retriever is None
            else retriever
        )

        self.answer_builder = (
            AnswerBuilder()
            if answer_builder is None
            else answer_builder
        )

    @staticmethod
    def make_telemetry(start_time):

        return {
            "latency_ms": round(
                (
                    time.perf_counter() - start_time
                ) * 1000,
                4
            ),

            "input_tokens": 0,

            "output_tokens": 0,

            "cost_usd": 0.0,

            "model": MODEL_NAME,
        }

    def predict(self, ticket):

        start_time = time.perf_counter()

        # Input validation errors indicate an
        # invalid caller request, not a model failure.
        validate_ticket(ticket)

        ticket_id = ticket["ticket_id"]

        try:

            results = self.retriever.search_ticket(
                ticket
            )

            analysis = analyze_ticket(
                ticket,
                results
            )

            routing = decide_routing(
                analysis,
                results
            )

            answer = self.answer_builder.build(
                analysis,
                routing
            )

            prediction = {
                **analysis,
                **answer,
                "ticket_id": ticket_id,
                "telemetry": self.make_telemetry(
                    start_time
                ),
            }

            validate_prediction(prediction)

        except Exception:

            # Isolate failures to the current ticket.
            # Never include exception details in
            # the returned prediction.

            prediction = make_fallback_prediction(
                ticket_id
            )

            prediction["telemetry"] = (
                self.make_telemetry(start_time)
            )

            validate_prediction(prediction)

        # Include prediction validation in the
        # measured processing latency.
        prediction["telemetry"] = (
            self.make_telemetry(start_time)
        )

        return prediction
