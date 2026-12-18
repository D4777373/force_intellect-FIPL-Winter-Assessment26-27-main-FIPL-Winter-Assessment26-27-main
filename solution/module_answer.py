from .answer_builder import (
    is_safe_public_solution,
    contains_restricted_content,
)


def select_passage(passages):

    if not passages:
        return None

    best = passages[0]

    if best["score"] < 0.24:
        return None

    if best["symptom_coverage"] < 0.25:
        return None

    if len(best["matched_terms"]) < 3:
        return None

    if contains_restricted_content(
        best["guidance"]
    ):

        return None

    # Similar scores for different procedures
    # may indicate unresolved ambiguity.
    if len(passages) > 1:

        second = passages[1]

        difference = (
            best["score"] - second["score"]
        )

        if difference < 0.035:

            return None

    return best


def build_module_grounded_answer(
    analysis,
    routing,
    historical_answer,
    passages,
):

    if routing["visibility"] != "direct":

        return historical_answer

    if routing.get("requires_technical_team"):

        return historical_answer

    if routing.get("conflicting_evidence"):

        return historical_answer

    if not analysis[
        "solvable_by_ai"
    ]["value"]:

        return historical_answer

    passage = select_passage(passages)

    if passage is None:

        return historical_answer

    guidance = passage["guidance"]

    if contains_restricted_content(guidance):

        return historical_answer

    is_clear = analysis["clarity"][
        "is_clear"
    ]

    historical_citations = list(
        historical_answer.get(
            "citations", []
        )
    )

    if is_clear:

        summary = (
            "The ERP module guidance describes "
            "this related support procedure: "
            + guidance
        )

        steps = [
            "Confirm that the reported incident "
            "matches the documented scenario.",
            guidance,
        ]

        confidence = min(
            0.80,
            0.35 + passage["score"],
        )

    else:

        summary = (
            "The knowledge base contains related "
            "guidance, but additional information "
            "is required before confirming "
            "that the procedure applies."
        )

        steps = [
            "Confirm the affected operation "
            "and missing details before "
            "changing any settings.",
            (
                "If the documented scenario "
                "is confirmed: " + guidance
            ),
        ]

        steps.extend(
            "Provide: " + field
            for field in analysis["clarity"][
                "missing_information"
            ]
        )

        confidence = min(
            0.35,
            0.15 + passage["score"],
        )

    # Preserve an existing grounded historical
    # answer unless the module passage provides
    # sufficiently strong additional context.
    if historical_citations:

        if (
            passage["score"] < 0.32
            or not is_clear
        ):

            return historical_answer

        previous = historical_answer.get(
            "solution"
        )

        if not is_safe_public_solution(previous):

            return historical_answer

        # Do not blindly combine independent
        # procedures that might conflict.
        #
        # Keep the historical answer and present
        # the module guidance as an alternative
        # that requires applicability verification.

        summary = previous["summary"]

        steps = [
            *previous["steps"],

            (
                "Related module guidance: "
                "before applying any changes, "
                "confirm the documented scenario. "
                + guidance
            ),
        ]

        confidence = min(
            historical_answer["confidence"],
            confidence,
        )

    solution = {
        "summary": summary,
        "steps": steps,
        "audience": (
            historical_answer["solution"]["audience"]
            if historical_citations
            else "client"
        ),
    }

    if not is_safe_public_solution(solution):

        return historical_answer

    citations = historical_citations

    existing_ids = {
        citation["id"]
        for citation in citations
    }

    if passage["source_id"] not in existing_ids:

        citations.append({
            "id": passage["source_id"],

            "source_type": "module_note",

            "relevance": passage["score"],

            "quote": None,
        })

    return {
        **historical_answer,

        "solution": solution,

        "citations": citations,

        "confidence": round(
            confidence, 4
        ),
    }
