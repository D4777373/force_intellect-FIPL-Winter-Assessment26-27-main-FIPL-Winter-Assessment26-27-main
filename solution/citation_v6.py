import re

from .answer_builder import (
    is_safe_public_solution,
)

from .evidence import build_citations

from .preprocessing import tokenize


STOP_TERMS = {
    "problem", "issue", "error", "system",
    "please", "help", "need", "working",
    "failed", "support", "urgent",
}


def usable_candidates(
    ticket,
    routing,
    assessor,
    answer_builder,
):

    candidates = []

    for result in routing.get("evidence", []):

        if result.source_type != "ticket":
            continue

        if result.is_technical:
            continue

        public_solution = (
            answer_builder.public_solutions.get(
                result.source_id
            )
        )

        if not is_safe_public_solution(
            public_solution
        ):

            continue

        assessment = assessor.assess(
            ticket,
            result,
        )

        if not assessment["accepted"]:
            continue

        candidates.append((
            result,
            assessment,
            public_solution,
        ))

    candidates.sort(
        key=lambda item: (
            -int(item[1]["exact_code"]),
            -item[0].score,
            -item[1]["weighted_coverage"],
            item[0].source_id,
        )
    )

    return candidates


def has_conflicting_code(
    ticket,
    result,
    assessor,
):

    return assessor.assess(
        ticket,
        result,
    )["conflicting_codes"]


def improve_grounded_answer(
    ticket,
    analysis,
    routing,
    answer,
    retriever,
    assessor,
    answer_builder,
):

    # Do not alter manual or restricted answers.
    if routing["visibility"] != "direct":

        return answer

    if routing.get("requires_technical_team"):

        return answer

    if routing.get("conflicting_evidence"):

        return answer

    if not analysis["solvable_by_ai"]["value"]:

        return answer

    # Preserve an already grounded answer.
    if answer.get("citations"):

        return answer

    candidates = usable_candidates(
        ticket,
        routing,
        assessor,
        answer_builder,
    )

    if not candidates:

        return answer

    result, assessment, public = candidates[0]

    exact = assessment["exact_code"]

    coverage = assessment["weighted_coverage"]

    matches = assessment["meaningful_matches"]

    all_evidence = routing.get("evidence", [])

    strongest_score = max(
        (
            item.score
            for item in all_evidence
        ),
        default=0.0,
    )

    # Prevent replacing stronger evidence with a
    # much weaker but publicly available repair.
    if not exact and (
        result.score < 0.75 * strongest_score
    ):

        return answer

    if any(
        assessor.assess(ticket, item)["exact_code"]
        for item in all_evidence
    ) and not exact:

        return answer

    strong_context = (
        exact
        or (
            matches >= 3
            and coverage >= 0.60
        )
    )

    if not strong_context:

        return answer

    updated = dict(answer)

    if not analysis["clarity"]["is_clear"]:

        # A related incident may justify requesting
        # confirmation of the affected operation,
        # without claiming that its repair applies.
        updated["solution"] = {
            "summary": (
                "A related historical support incident "
                "contains a possible resolution, but "
                "the current incident needs clarification "
                "before that resolution can be applied."
            ),
            "steps": [
                "Confirm whether the reported issue "
                "matches this related symptom: "
                + public["summary"],
                *[
                    "Provide: " + field
                    for field in analysis["clarity"][
                        "missing_information"
                    ]
                ],
            ],
            "audience": "client",
        }

        # Avoid quoting historical solution text in
        # clarification. It may itself contain a fix.
        updated["solution"]["steps"][0] = (
            "Confirm the affected business operation "
            "and exact observed symptom before using "
            "the related historical resolution."
        )

        # Use the historical resolution as explicit
        # conditional guidance only for exact codes.
        if not exact:

            return answer

        updated["solution"]["summary"] = (
            "A historical incident with the same "
            "reported error code was found. Confirm "
            "that the operation and symptoms match "
            "before applying any resolution."
        )

        updated["confidence"] = 0.25

    else:

        updated["solution"] = {
            "summary": (
                "A related historical solution suggests: "
                + public["summary"]
            ),
            "steps": list(public["steps"]),
            "audience": public["audience"],
        }

        updated["confidence"] = round(
            min(0.75, 0.35 + 0.40 * coverage),
            4,
        )

    if not is_safe_public_solution(
        updated["solution"]
    ):

        return answer

    updated["citations"] = build_citations(
        [result]
    )

    updated["similar_ticket_ids"] = [
        result.source_id
    ]

    return updated
