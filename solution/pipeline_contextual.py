import copy
import time

from collections import Counter

from .pipeline_final import (
    PredictionPipelineFinal,
)

from .fused_passages import (
    FusedPassageRetriever,
)

from .contextual_agent import (
    ContextualAgent,
)

from .answer_builder import (
    is_safe_public_solution,
    contains_restricted_content,
)

from .schemas import validate_prediction


class PredictionPipelineContextual:

    def __init__(
        self,
        baseline=None,
        retriever=None,
        agent=None,
        review_manual=True,
    ):

        self.baseline = (
            PredictionPipelineFinal()
            if baseline is None
            else baseline
        )

        self.retriever = (
            FusedPassageRetriever()
            if retriever is None
            else retriever
        )

        self.agent = (
            ContextualAgent()
            if agent is None
            else agent
        )

        self.review_manual = review_manual

        self.stats = Counter()

        # Load trusted module passages directly.
        # The model cannot invent guidance.

        self.trusted_passages = {
            p["passage_id"]: p
            for p in (
                self.baseline
                .passage_retriever
                .passages
            )
        }

    def predict(self, ticket):

        start = time.perf_counter()

        original = self.baseline.predict(ticket)

        prediction = copy.deepcopy(original)

        self.stats["processed"] += 1

        usage = {
            "input_tokens": 0,
            "output_tokens": 0,
        }

        status = "baseline"

        def finish():

            prediction["telemetry"] = {
                "latency_ms": round(
                    (time.perf_counter() - start)
                    * 1000,
                    4,
                ),

                "input_tokens":
                    usage["input_tokens"],

                "output_tokens":
                    usage["output_tokens"],

                "cost_usd": 0.0,

                "model": (
                    "contextual-qwen:" + status
                ),
            }

            validate_prediction(prediction)

            self.stats[status] += 1

            return prediction

        # Never change restricted predictions.

        if (
            original["requires_technical_team"]
            or original["visibility"]
                == "technical_restricted"
            or original["technical_solution"]
                is not None
        ):

            status = "restricted_preserved"

            return finish()

        # Preserve existing grounded answers.

        if original["citations"]:

            status = "grounded_preserved"

            return finish()

        manual = (
            not original["solvable_by_ai"]["value"]
            or original["visibility"] == "manual"
        )

        if manual and not self.review_manual:

            status = "manual_preserved"

            return finish()

        try:

            # Independently screen for historical
            # technical candidates before using
            # public module guidance.

            historical = (
                self.baseline.retriever
                .search_ticket(ticket)
            )

            # Assess relevance before treating a
            # historical match as technical evidence.
            accepted = self.baseline.assessor.select(
                ticket,
                historical,
            )

            technical_evidence = [
                result
                for result in accepted
                if result.is_technical
            ]

            if technical_evidence:

                status = "technical_evidence_guard"

                return finish()

            # Irrelevant technical search results
            # must not block public knowledge review.
            if any(
                result.is_technical
                for result in historical
            ):

                self.stats[
                    "irrelevant_technical_filtered"
                ] += 1

            candidates = self.retriever.search(
                ticket,
                top_k=3,
            )

            trusted = []

            for p in candidates:

                source = self.trusted_passages.get(
                    p["passage_id"]
                )

                if source is None:

                    continue

                if (
                    contains_restricted_content(
                        source["guidance"]
                    )
                    or contains_restricted_content(
                        source["symptom"]
                    )
                ):

                    continue

                # Preserve retrieval scores, but
                # obtain text from the trusted
                # source rather than the model.

                trusted.append({
                    **p,
                    **source,
                })

            if not trusted:

                status = "no_candidates"

                return finish()

            # Require stronger evidence before
            # reconsidering a manual decision.

            if manual:

                accepted_public_modules = {
                    result.source_id
                    for result in accepted
                    if (
                        not result.is_technical
                        and result.source_type
                            == "module_note"
                    )
                }

                trusted = [
                    p for p in trusted
                    if (
                        p["semantic_score"] >= 0.50

                        or (
                            p["semantic_score"] >= 0.35
                            and p["lexical_score"] >= 0.25
                        )

                        or (
                            p["semantic_score"] >= 0.35
                            and p["source_id"]
                                in accepted_public_modules
                        )
                    )
                ]

                if not trusted:

                    status = "manual_preserved"

                    return finish()

            self.stats["llm_calls"] += 1

            decision, usage = self.agent.assess(
                ticket,
                trusted,
            )

            if (
                decision is None
                or decision["intent"] != "support"
                or decision["choice"] == 0
            ):

                status = (
                    self.agent.last_status
                )

                return finish()

            index = decision["choice"] - 1

            if not 0 <= index < len(trusted):

                status = "invalid_choice"

                return finish()

            selected = trusted[index]

            score = max(
                selected["semantic_score"],
                selected["lexical_score"],
            )

            solution = {
                "summary": (
                    "A related documented support "
                    "procedure may apply. Confirm "
                    "the stated conditions before "
                    "making changes."
                ),

                "steps": [
                    (
                        "Confirm the documented "
                        "condition: "
                        + selected["symptom"]
                    ),

                    (
                        "If confirmed: "
                        + selected["guidance"]
                    ),
                ],

                "audience": "support",
            }

            if not original["clarity"]["is_clear"]:

                solution["steps"].extend(
                    "Provide: " + field

                    for field in original[
                        "clarity"
                    ]["missing_information"]
                )

            if not is_safe_public_solution(
                solution
            ):

                status = "unsafe_solution_rejected"

                return finish()

            prediction["solution"] = solution

            prediction["citations"] = [{
                "id": selected["source_id"],
                "source_type": "module_note",
                "relevance": min(
                    1.0,
                    max(0.0, score),
                ),
                "quote": None,
            }]

            prediction["confidence"] = round(
                min(
                    0.45,
                    0.20 + 0.25 * score,
                ),
                4,
            )

            if manual:

                prediction["solvable_by_ai"] = {
                    "value": True,
                    "confidence": 0.45,
                    "reason": (
                        "Contextual review identifies "
                        "a possible existing ERP "
                        "support procedure. Its "
                        "applicability requires "
                        "confirmation."
                    ),
                }

                prediction["visibility"] = "direct"

                status = "manual_recovered"

            else:

                status = "support_enhanced"

            validate_prediction(prediction)

            return finish()

        except Exception:

            prediction = copy.deepcopy(original)

            status = "fallback"

            return finish()
