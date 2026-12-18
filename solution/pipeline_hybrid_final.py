import copy
import time

from .pipeline_final import PredictionPipelineFinal

from .semantic_passages import (
    SemanticPassageRetriever,
)

from .llm_evidence_verifier import (
    LLMEvidenceVerifier,
)

from .answer_builder import (
    contains_restricted_content,
    is_safe_public_solution,
)

from .schemas import validate_prediction


class PredictionPipelineHybridFinal:

    def __init__(
        self,
        semantic_retriever=None,
        verifier=None,
        semantic_threshold=0.35,
    ):

        self.baseline = PredictionPipelineFinal()
        if not 0 <= semantic_threshold <= 1:
            raise ValueError("Invalid semantic threshold")

        self.semantic_threshold = semantic_threshold


        self.semantic = (
            SemanticPassageRetriever()
            if semantic_retriever is None
            else semantic_retriever
        )

        self.verifier = (
            LLMEvidenceVerifier()
            if verifier is None
            else verifier
        )

        self.stats = {
            "processed": 0,
            "baseline_retained": 0,
            "semantic_searches": 0,
            "llm_attempted": 0,
            "llm_selected": 0,
            "hybrid_answers": 0,
            "fallback": 0,
        }

    def predict(self, ticket):

        start = time.perf_counter()

        prediction = self.baseline.predict(ticket)

        original = copy.deepcopy(prediction)

        self.stats["processed"] += 1

        usage = {
            "input_tokens": 0,
            "output_tokens": 0,
        }

        llm_attempted = False

        try:

            eligible = (
                prediction["visibility"] == "direct"
                and prediction["solvable_by_ai"]["value"]
                and not prediction["requires_technical_team"]
                and prediction["technical_solution"] is None
                and not prediction["citations"]
            )

            if eligible:

                self.stats["semantic_searches"] += 1

                passages = self.semantic.search(
                    ticket,
                    top_k=3,
                )

                # Provisional minimum similarity.
                # Calibrate using separate development tests.

                candidates = [
                    p for p in passages
                    if p["semantic_score"] >= self.semantic_threshold
                    and not contains_restricted_content(
                        p["symptom"]
                    )
                    and not contains_restricted_content(
                        p["guidance"]
                    )
                ]

                if candidates:

                    self.stats["llm_attempted"] += 1

                    llm_attempted = True

                    selected, usage = self.verifier.verify(
                        ticket,
                        candidates,
                    )

                    if selected is not None:

                        self.stats["llm_selected"] += 1

                        solution = {
                            "summary": (
                                "The knowledge base contains "
                                "potentially relevant guidance. "
                                "Confirm that the documented "
                                "scenario applies before "
                                "making changes."
                            ),
                            "steps": [
                                (
                                    "Confirm whether this "
                                    "documented condition applies: "
                                    + selected["symptom"]
                                ),
                                (
                                    "If confirmed: "
                                    + selected["guidance"]
                                ),
                            ],
                            "audience": "support",
                        }

                        if not prediction[
                            "clarity"
                        ]["is_clear"]:

                            solution["steps"].extend(
                                "Provide: " + field
                                for field in prediction[
                                    "clarity"
                                ]["missing_information"]
                            )

                        if is_safe_public_solution(
                            solution
                        ):

                            prediction["solution"] = solution

                            prediction["citations"] = [{
                                "id": selected["source_id"],
                                "source_type": "module_note",
                                "relevance": max(
                                    0.0,
                                    min(
                                        1.0,
                                        selected[
                                            "semantic_score"
                                        ],
                                    ),
                                ),
                                "quote": None,
                            }]

                            prediction["confidence"] = min(
                                0.45,
                                0.20 + 0.25 * selected[
                                    "semantic_score"
                                ],
                            )

                            validate_prediction(prediction)

                            self.stats["hybrid_answers"] += 1

        except Exception:

            prediction = original

            self.stats["fallback"] += 1

        improved = (
            prediction["citations"]
            != original["citations"]
        )

        if not improved:

            self.stats["baseline_retained"] += 1

        prediction["telemetry"] = {
            "latency_ms": round(
                (time.perf_counter() - start)
                * 1000,
                4,
            ),
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "cost_usd": 0.0,
            "model": (
                "hybrid-semantic-qwen"
                if improved
                else (
                    "final-after-llm-abstention"
                    if llm_attempted
                    else "final-deterministic"
                )
            ),
        }

        validate_prediction(prediction)

        return prediction
