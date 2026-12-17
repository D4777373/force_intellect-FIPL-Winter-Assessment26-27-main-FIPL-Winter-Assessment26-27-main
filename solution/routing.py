from .evidence import select_evidence


def decide_routing(analysis, results):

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

    if not clear:

        return {
            "visibility": "direct",
            "requires_technical_team": False,
            "evidence": [],
        }

    evidence = select_evidence(results)

    if not evidence:

        return {
            "visibility": "direct",
            "requires_technical_team": False,
            "evidence": [],
        }

    ticket_evidence = [
        item
        for item in evidence
        if item.source_type == "ticket"
    ]

    if ticket_evidence:

        strongest = ticket_evidence[0]

        technical = strongest.is_technical

        # Conflicting high-ranking evidence
        # requires conservative handling.
        conflicting = any(
            item.is_technical != technical
            and abs(
                item.score - strongest.score
            ) <= 0.10
            for item in ticket_evidence[1:]
        )

        if conflicting:

            return {
                "visibility": "technical_restricted",
                "requires_technical_team": True,
                "evidence": evidence,
                "conflicting_evidence": True,
            }

        if technical:

            return {
                "visibility": "technical_restricted",
                "requires_technical_team": True,
                "evidence": evidence,
            }

    return {
        "visibility": "direct",
        "requires_technical_team": False,
        "evidence": evidence,
    }
