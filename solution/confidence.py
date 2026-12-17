def calculate_confidence(
    analysis,
    routing,
    answer_available=False
):

    if not analysis[
        "solvable_by_ai"
    ]["value"]:

        # No solution is being proposed.
        return 0.0

    if not analysis[
        "clarity"
    ]["is_clear"]:

        return 0.15

    evidence = routing.get(
        "evidence", []
    )

    if not evidence:

        return 0.10

    strongest_score = max(
        item.score
        for item in evidence
    )

    information_quality = 1.0

    ticket_evidence = [
        item
        for item in evidence
        if item.source_type == "ticket"
    ]

    agreement = 0.0

    if len(ticket_evidence) >= 2:

        technical = ticket_evidence[0].is_technical

        agreement = sum(
            item.is_technical == technical
            for item in ticket_evidence
        ) / len(ticket_evidence)

    confidence = (
        0.70 * strongest_score
        + 0.20 * information_quality
        + 0.10 * agreement
    )

    if routing.get(
        "conflicting_evidence", False
    ):

        confidence = min(
            confidence, 0.35
        )

    if not answer_available:

        confidence = min(
            confidence, 0.25
        )

    return round(
        max(0.0, min(confidence, 1.0)),
        4
    )
