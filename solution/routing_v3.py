def decide_routing_v3(
    ticket,
    analysis,
    results,
    assessor,
):

    solvable = analysis[
        "solvable_by_ai"
    ]["value"]

    clear = analysis[
        "clarity"
    ]["is_clear"]

    if not solvable:

        return {
            "visibility": "manual",
            "requires_technical_team": False,
            "evidence": [],
        }

    evidence = assessor.select(
        ticket,
        results
    )

    ticket_evidence = [
        item
        for item in evidence
        if item.source_type == "ticket"
    ]

    technical = False

    conflicting = False

    if ticket_evidence:

        strongest = ticket_evidence[0]

        strongest_assessment = assessor.assess(
            ticket,
            strongest,
        )

        technical = strongest.is_technical

        for candidate in ticket_evidence[1:]:

            candidate_assessment = assessor.assess(
                ticket,
                candidate,
            )

            if (
                candidate.is_technical != technical
                and abs(
                    candidate.score - strongest.score
                ) <= 0.10
                and (
                    candidate_assessment["exact_code"]
                    == strongest_assessment["exact_code"]
                )
            ):

                conflicting = True

        if conflicting:

            technical = True

        if not clear and technical:

            # For an incomplete ticket, require
            # stronger grounds for technical routing.
            technical = (
                strongest_assessment["exact_code"]
                or (
                    strongest_assessment[
                        "meaningful_matches"
                    ] >= 3
                    and strongest_assessment[
                        "weighted_coverage"
                    ] >= 0.60
                )
                or conflicting
            )

    return {
        "visibility": (
            "technical_restricted"
            if technical
            else "direct"
        ),

        "requires_technical_team": technical,

        "evidence": evidence,

        "conflicting_evidence": conflicting,

        "needs_clarification": not clear,
    }
