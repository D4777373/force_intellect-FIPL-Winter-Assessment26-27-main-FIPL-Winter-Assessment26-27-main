import re

from .preprocessing import (
    normalize_text,
    tokenize,
    build_ticket_query,
)


GENERIC_WORDS = {
    "system", "software", "erp",
    "problem", "issue", "error",
    "working", "work", "check",
    "fix", "urgent", "asap",
    "not", "something", "anything",
    "nothing", "wrong", "failed",
    "page", "screen", "bad",
    "kindly", "resolve", "today",
}


ACTION_WORDS = {
    "post", "posting", "approve",
    "approval", "save", "saving",
    "print", "printing", "preview",
    "submit", "download", "upload",
    "run", "open", "export", "login",
    "calculate", "publish", "send",
    "receive", "match", "transfer",
}


SYMPTOM_WORDS = {
    "missing", "blocked", "stuck",
    "failed", "wrong", "incorrect",
    "empty", "stopped", "rejected",
    "timeout", "unavailable",
    "duplicate", "zero", "locked",
    "blank", "visible", "cannot",
    "unable", "crash", "crashes",
    "truncated", "outdated",
}


ERROR_CODE_PATTERN = re.compile(
    r"\b[a-z]{2,5}"
    r"(?:-[a-z0-9]+)*"
    r"-\d{2,6}\b"
)


def assess_clarity(
    ticket,
    module="other",
    solvable=True
):

    text = normalize_text(
        build_ticket_query(ticket)
    )

    tokens = set(tokenize(text))

    meaningful_tokens = (
        tokens - GENERIC_WORDS
    )

    has_error_code = bool(
        ERROR_CODE_PATTERN.search(text)
    )

    has_action = bool(
        tokens & ACTION_WORDS
    )

    has_symptom = bool(
        tokens & SYMPTOM_WORDS
    )

    missing = []

    # Non-support requests can still be clear.
    if not solvable:

        if len(meaningful_tokens) >= 2:

            return {
                "is_clear": True,
                "missing_information": [],
                "suggested_rewrite": None,
            }

    if not meaningful_tokens:

        missing.extend([
            "affected ERP module or screen",
            "action being attempted",
            "observed problem or error message",
        ])

    elif module == "other" and not has_error_code:

        if len(meaningful_tokens) < 4:

            missing.append(
                "affected ERP module or screen"
            )

        if not has_action:

            missing.append(
                "action being attempted"
            )

        if not has_symptom:

            missing.append(
                "observed problem or error message"
            )

    elif not has_error_code:

        if len(meaningful_tokens) < 2:

            missing.append(
                "specific details of the problem"
            )

        if not has_symptom and not has_action:

            missing.append(
                "observed problem or failed action"
            )

    if missing:

        # Use a safe template instead of echoing
        # potentially manipulative ticket text.
        return {
            "is_clear": False,
            "missing_information": missing,
            "suggested_rewrite": (
                "In [ERP module or screen], I tried "
                "to [action]. I expected [result], "
                "but observed [problem or exact "
                "error message]. The affected "
                "record is [reference, if applicable]."
            ),
        }

    return {
        "is_clear": True,
        "missing_information": [],
        "suggested_rewrite": None,
    }
