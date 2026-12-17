from .answer_builder import (
    AnswerBuilder,
    clarification_solution,
    is_safe_public_solution,
    technical_public_solution,
)

from .evidence import build_citations


class EvidenceAwareAnswerBuilder(AnswerBuilder):

    def build(self, analysis, routing):

        evidence = routing.get(
            "evidence", []
        )

        visibility = routing["visibility"]

        clear = analysis[
            "clarity"
        ]["is_clear"]

        technical = routing[
            "requires_technical_team"
        ]

        # Manual requests continue using the
        # original verified behavior.
        if visibility == "manual":

            return super().build(
                analysis,
                routing
            )

        # Do not propose a specific repair when
        # the incident lacks sufficient detail.
        if not clear:

            if technical:

                supporting = [
                    item
                    for item in evidence
                    if (
                        item.source_type == "ticket"
                        and item.is_technical
                    )
                ][:1]

                return {
                    "visibility": "technical_restricted",

                    "requires_technical_team": True,

                    "solution": technical_public_solution(),

                    "technical_solution": {
                        "root_cause_hypothesis": (
                            "Further information is required "
                            "to establish the cause."
                        ),

                        "fix_steps": [
                            "Collect missing incident details.",
                            "Investigate the current problem "
                            "before applying any repair.",
                        ],
                    },

                    # Evidence supports the escalation,
                    # not a confirmed technical repair.
                    "citations": build_citations(
                        supporting
                    ),

                    "similar_ticket_ids": [
                        item.source_id
                        for item in supporting
                    ],

                    "confidence": 0.20,
                }

            return {
                "visibility": "direct",

                "requires_technical_team": False,

                "solution": clarification_solution(),

                "technical_solution": None,

                "citations": [],

                "similar_ticket_ids": [],

                "confidence": 0.15,
            }

        if technical:

            return super().build(
                analysis,
                routing,
            )

        # For normal tickets, examine the best
        # historical ticket rather than requiring
        # evidence[0] to be a historical ticket.

        usable = []

        for item in evidence:

            if item.source_type != "ticket":
                continue

            if item.is_technical:
                continue

            candidate = self.public_solutions.get(
                item.source_id
            )

            if is_safe_public_solution(candidate):

                usable.append(item)

        # Do not substitute an unrelated lower-ranked
        # repair merely because it passes filtering.
        if usable:

            strongest = usable[0]

            if (
                evidence
                and strongest.score
                >= 0.75 * evidence[0].score
            ):

                updated_routing = {
                    **routing,

                    "evidence": [
                        strongest
                    ] + [
                        item
                        for item in evidence
                        if item.source_id
                        != strongest.source_id
                    ],
                }

                return super().build(
                    analysis,
                    updated_routing,
                )

        return super().build(
            analysis,
            routing,
        )
