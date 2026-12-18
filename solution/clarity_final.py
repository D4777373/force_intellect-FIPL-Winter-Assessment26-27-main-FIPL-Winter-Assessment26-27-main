import re

from .clarity import assess_clarity
from .preprocessing import build_ticket_query
from .passage_retrieval import normalize_terms


MISSING_INFORMATION_PATTERNS = {

    "Representative sample or example": (
        r"\b(?:no|without|missing)\s+"
        r"(?:a\s+|the\s+)?"
        r"(?:sample|example)\b"
    ),

    "Required file or attachment": (
        r"\b(?:don't have|do not have|"
        r"haven't got|cannot provide|"
        r"not available)\b"
        r".{0,65}\b"
        r"(?:file|attachment|screenshot|"
        r"sample|example|log)\b"
    ),

    "Current transaction or processing status": (
        r"\b(?:don't have|do not have|"
        r"not sure|unknown|don't know|"
        r"do not know|not available)\b"
        r".{0,65}\b"
        r"(?:status|statuses|state)\b"
    ),

    "Applicable configuration or mapping": (
        r"\b(?:don't know|do not know|"
        r"don't have|do not have|"
        r"not sure|unknown)\b"
        r".{0,70}\b"
        r"(?:mapping|matching number|"
        r"configuration|setting|list|"
        r"version|format)\b"
    ),

    "Confirmed scope of the request": (
        r"\b(?:still deciding|not decided|"
        r"not yet decided|not confirmed|"
        r"yet to confirm)\b"
        r".{0,80}\b"
        r"(?:scope|topic|requirements|"
        r"participants|people|quantity)\b"
    ),
}


REQUEST_PATTERN = re.compile(
    r"\b(?:"
    r"how\s+(?:do|can|to|should|could)|"
    r"can\s+(?:we|i|you|support)|"
    r"could\s+(?:we|you)|"
    r"where\s+(?:do|can|to)|"
    r"what\s+(?:should|can|is)|"
    r"need\s+to|want\s+to"
    r")\b",
    re.IGNORECASE,
)


DISCREPANCY_PATTERN = re.compile(
    r"\b(?:"
    r"does not match|doesn't match|"
    r"differs from|different from|"
    r"disagree|twice|doubled|"
    r"duplicate|instead of|"
    r"not equal|mismatch|"
    r"incorrect|truncated"
    r")\b",
    re.IGNORECASE,
)


NUMBER_CONTRAST_PATTERN = re.compile(
    r"\b\d+\b.{0,90}"
    r"\b(?:but|against|instead of|"
    r"expected|actual)\b"
    r".{0,90}\b\d+\b",
    re.IGNORECASE,
)


ERROR_CODE_PATTERN = re.compile(
    r"\b[a-z]{2,5}"
    r"(?:-[a-z0-9]+)*"
    r"-\d{2,6}\b",
    re.IGNORECASE,
)


def clarification(missing):

    return {
        "is_clear": False,

        "missing_information": list(
            dict.fromkeys(missing)
        ),

        "suggested_rewrite": (
            "In [affected ERP operation], "
            "I observed [specific problem]. "
            "The expected result was [result]. "
            "The relevant records, settings, "
            "processing status and examples "
            "are [available details]."
        ),
    }


def clear_result():

    return {
        "is_clear": True,
        "missing_information": [],
        "suggested_rewrite": None,
    }


def explicit_missing_information(ticket):

    text = build_ticket_query(ticket)

    text = text.casefold().replace(
        "’", "'"
    )

    missing = []

    for field, pattern in (
        MISSING_INFORMATION_PATTERNS.items()
    ):

        if re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        ):

            missing.append(field)

    return missing


def assess_clarity_final(
    ticket,
    module,
    solvable,
    passages=None,
):

    text = build_ticket_query(ticket)

    terms = normalize_terms(text)

    missing = explicit_missing_information(
        ticket
    )

    # Explicitly unavailable essential details
    # take precedence over an error code.
    if missing:

        return clarification(missing)

    baseline = assess_clarity(
        ticket,
        module=module,
        solvable=solvable,
    )

    # Specific quantitative or qualitative
    # discrepancies are useful evidence.
    if len(terms) >= 4 and (
        DISCREPANCY_PATTERN.search(text)
        or NUMBER_CONTRAST_PATTERN.search(text)
    ):

        return clear_result()

    # An operational question does not have
    # to contain conventional failure words.
    if (
        REQUEST_PATTERN.search(text)
        and len(terms) >= 4
        and module != "other"
    ):

        return clear_result()

    # A well-matched knowledge passage may
    # identify a recognizable support scenario.
    if passages:

        strongest = passages[0]

        if (
            strongest["score"] >= 0.40
            and strongest["symptom_coverage"]
            >= 0.50
            and len(
                strongest["symptom_matches"]
            ) >= 2
            and len(terms) >= 4
        ):

            return clear_result()

    return baseline
