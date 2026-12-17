import re


MIN_EVIDENCE_SCORE = 0.20

GENERIC_MATCH_WORDS = {
    "not", "no", "without", "cannot",
    "unable", "missing", "wrong",
    "working", "work", "failed",
    "error", "issue", "problem",
    "check", "system", "please",
    "urgent", "stopped", "stuck",
}


ERROR_CODE_PATTERN = re.compile(
    r"[a-z]{2,5}(?:-[a-z0-9]+)*-\d{2,6}",
    re.IGNORECASE,
)


def has_matching_error_code(result):

    return any(
        ERROR_CODE_PATTERN.fullmatch(token)
        for token in result.matched_tokens
    )


def is_reliable_evidence(result):

    meaningful_matches = (
        set(result.matched_tokens)
        - GENERIC_MATCH_WORDS
    )

    if has_matching_error_code(result):
        return True

    return (
        result.score >= MIN_EVIDENCE_SCORE
        and len(meaningful_matches) >= 2
    )


def select_evidence(results):

    selected = [
        result
        for result in results
        if is_reliable_evidence(result)
    ]

    return sorted(
        selected,
        key=lambda result: (
            -result.score,
            result.source_id,
        )
    )


def build_citations(results):

    citations = []
    seen = set()

    for result in results:

        if result.source_id in seen:
            continue

        seen.add(result.source_id)

        citations.append({
            "source_type": result.source_type,
            "id": result.source_id,
            "relevance": round(
                result.score, 4
            ),
            "quote": None,
        })

    return citations
