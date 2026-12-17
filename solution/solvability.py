import re

from .preprocessing import (
    normalize_text,
    build_ticket_query,
)


OUT_OF_SCOPE_PATTERNS = {
    "training": (
        r"\b(?:train|training|workshop|"
        r"training session|teach our team)\b"
    ),

    "new_feature": (
    r"\b(?:build|develop|create|add|design|"
    r"implement)\b.{0,60}?"
    r"\b(?:new|custom|additional)\s+"
    r"(?:[a-z0-9-]+\s+){0,4}"
    r"(?:feature|report|dashboard|module|"
    r"portal|integration|functionality|"
    r"workflow|screen|page)s?\b"
),

    "commercial": (
        r"\b(?:pricing|price quote|licen[cs]e cost|"
        r"licen[cs]e renewal|subscription cost|"
        r"commercial proposal)\b"
    ),

    "hardware": (
        r"\b(?:replace|repair|purchase|buy)\b"
        r".{0,40}"
        r"\b(?:laptop|printer|computer|"
        r"keyboard|monitor|scanner)\b"
    ),

    "new_project": (
        r"\b(?:new implementation project|"
        r"new erp implementation|"
        r"new branch rollout)\b"
    ),
}


SUPPORT_PROBLEM_PATTERN = (
    r"\b(?:not working|cannot|unable|"
    r"failed|failing|failure|error|"
    r"stopped|blocked|missing|"
    r"incorrect|wrong|crash|stuck|"
    r"timeout|exception)\b"
)


def assess_solvability(ticket):

    text = normalize_text(
        build_ticket_query(ticket)
    )

    # Missing text is not proof of an
    # out-of-scope request.
    if not text:

        return {
            "value": True,
            "confidence": 0.30,
            "reason": (
                "Insufficient information to determine "
                "the request type."
            ),
        }

    has_support_problem = bool(
        re.search(
            SUPPORT_PROBLEM_PATTERN,
            text
        )
    )

    for category, pattern in (
        OUT_OF_SCOPE_PATTERNS.items()
    ):

        if re.search(pattern, text):

            # A problem may mention training
            # or a report while describing
            # an existing software failure.
            if has_support_problem:

                return {
                    "value": True,
                    "confidence": 0.55,
                    "reason": (
                        "The ticket contains a possible "
                        "support problem and a separate "
                        "request; further review is needed."
                    ),
                }

            return {
                "value": False,
                "confidence": 0.85,
                "reason": (
                    "The request appears to concern "
                    f"{category.replace('_', ' ')} "
                    "rather than a standard ERP "
                    "support problem."
                ),
            }

    if has_support_problem:

        return {
            "value": True,
            "confidence": 0.80,
            "reason": (
                "The ticket describes a possible "
                "existing-system support problem."
            ),
        }

    return {
        "value": True,
        "confidence": 0.45,
        "reason": (
            "No definite out-of-scope intent was "
            "identified; further analysis is needed."
        ),
    }
