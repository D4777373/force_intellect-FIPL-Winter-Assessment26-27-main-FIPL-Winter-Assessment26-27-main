import time

from .pipeline import (
    PredictionPipeline,
    make_fallback_prediction,
)

from .bm25 import BM25Retriever

from .analysis import analyze_ticket

from .evidence_v3 import EvidenceAssessor

from .routing_v3 import decide_routing_v3

from .answer_builder_v3 import (
    EvidenceAwareAnswerBuilder,
)

from .schemas import (
    validate_ticket,
    validate_prediction,
)


class PredictionPipelineV3(PredictionPipeline):

    def __init__(self, retriever=None):

        self.retriever = (
            BM25Retriever()
            if retriever is None
            else retriever
        )

        self.answer_builder = (
            EvidenceAwareAnswerBuilder()
        )

        self.assessor = EvidenceAssessor(
            self.retriever.documents
        )

    def predict(self, ticket):

        start = time.perf_counter()

        validate_ticket(ticket)

        ticket_id = ticket["ticket_id"]

        try:

            results = (
                self.retriever.search_ticket(
                    ticket
                )
            )

            # Keep existing analysis unchanged
            # during this evidence experiment.
            analysis = analyze_ticket(
                ticket,
                results,
            )

            routing = decide_routing_v3(
                ticket,
                analysis,
                results,
                self.assessor,
            )

            answer = self.answer_builder.build(
                analysis,
                routing,
            )

            prediction = {
                **analysis,
                **answer,

                "ticket_id": ticket_id,

                "telemetry": self.make_telemetry(
                    start
                ),
            }

            prediction["telemetry"]["model"] = (
                "v3-bm25-evidence"
            )

            validate_prediction(prediction)

        except Exception:

            prediction = (
                make_fallback_prediction(
                    ticket_id
                )
            )

        prediction["telemetry"] = (
            self.make_telemetry(start)
        )

        prediction["telemetry"]["model"] = (
            "v3-bm25-evidence"
        )

        validate_prediction(prediction)

        return prediction
