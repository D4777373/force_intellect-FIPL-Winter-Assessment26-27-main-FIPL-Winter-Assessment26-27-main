import re
import math
from collections import Counter

from .preprocessing import (
    tokenize,
    build_ticket_query,
)

from .evidence import GENERIC_MATCH_WORDS


ERROR_CODE_PATTERN = re.compile(
    r"[a-z]{2,5}(?:-[a-z0-9]+)*-\d{2,6}",
    re.IGNORECASE,
)

ADDITIONAL_GENERIC_WORDS = {
    "help", "need", "please", "request",
    "support", "ticket", "urgent",
    "today", "getting", "showing",
    "still", "happening", "user",
    "something", "anything", "erp",
    "system", "kindly",
}

GENERIC_WORDS = (
    GENERIC_MATCH_WORDS
    | ADDITIONAL_GENERIC_WORDS
)


def extract_codes(tokens):

    return {
        token.casefold()
        for token in tokens
        if ERROR_CODE_PATTERN.fullmatch(token)
    }


class EvidenceAssessor:

    def __init__(self, documents):

        self.documents = {
            d["id"]: d
            for d in documents
        }

        self.document_tokens = {}

        self.document_codes = {}

        frequencies = Counter()

        for source_id, document in (
            self.documents.items()
        ):

            tokens = set(
                tokenize(document.get("text", ""))
            )

            codes = extract_codes(tokens)

            codes.update(
                code.casefold()
                for code in (
                    document.get("error_codes") or []
                )
                if isinstance(code, str)
            )

            tokens.update(codes)

            self.document_tokens[source_id] = tokens

            self.document_codes[source_id] = codes

            frequencies.update(tokens)

        n = len(self.documents)

        self.idf = {
            token: math.log(
                1 + (n - frequency + 0.5)
                / (frequency + 0.5)
            )
            for token, frequency
            in frequencies.items()
        }

    def assess(self, ticket, result):

        query_tokens = set(
            tokenize(build_ticket_query(ticket))
        )

        query_codes = extract_codes(
            query_tokens
        )

        source_tokens = self.document_tokens.get(
            result.source_id, set()
        )

        source_codes = self.document_codes.get(
            result.source_id, set()
        )

        exact_codes = query_codes & source_codes

        conflicting_codes = bool(
            query_codes
            and source_codes
            and not exact_codes
        )

        meaningful_query = (
            query_tokens - GENERIC_WORDS
        )

        meaningful_matches = (
            meaningful_query & source_tokens
        )

        weighted_matches = sum(
            self.idf.get(token, 0.0)
            for token in meaningful_matches
        )

        weighted_query = sum(
            self.idf.get(token, 1.0)
            for token in meaningful_query
        )

        coverage = (
            weighted_matches / weighted_query
            if weighted_query
            else 0.0
        )

        if conflicting_codes:

            accepted = False

            reason = "conflicting_error_codes"

        elif exact_codes:

            accepted = True

            reason = "exact_error_code"

        elif (
            len(meaningful_matches) >= 2
            and coverage >= 0.25
            and result.score >= 0.05
        ):

            accepted = True

            reason = "informative_term_agreement"

        elif (
            len(meaningful_matches) >= 1
            and weighted_matches >= 2.5
            and coverage >= 0.60
            and result.score >= 0.10
        ):

            accepted = True

            reason = "strong_distinctive_term"

        else:

            accepted = False

            reason = "insufficient_evidence"

        return {
            "accepted": accepted,
            "reason": reason,
            "exact_code": bool(exact_codes),
            "conflicting_codes": conflicting_codes,
            "meaningful_matches": len(
                meaningful_matches
            ),
            "weighted_coverage": round(
                coverage, 4
            ),
        }

    def select(self, ticket, results):

        accepted = []

        for result in results:

            assessment = self.assess(
                ticket,
                result
            )

            if assessment["accepted"]:

                accepted.append((
                    result,
                    assessment,
                ))

        accepted.sort(
            key=lambda pair: (
                -int(pair[1]["exact_code"]),
                -pair[0].score,
                -pair[1]["weighted_coverage"],
                pair[0].source_id,
            )
        )

        return [
            result
            for result, _ in accepted
        ]
