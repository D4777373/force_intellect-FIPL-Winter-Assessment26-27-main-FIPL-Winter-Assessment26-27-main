import re

from .bm25 import BM25Retriever
from .semantic import SemanticRetriever

from .retrieval import SearchResult

from .preprocessing import (
    tokenize,
    build_ticket_query,
)


ERROR_CODE_PATTERN = re.compile(
    r"[a-z]{2,5}(?:-[a-z0-9]+)*-\d{2,6}",
    re.IGNORECASE,
)


def extract_error_codes(text):

    return {
        token.casefold()
        for token in tokenize(text)
        if ERROR_CODE_PATTERN.fullmatch(token)
    }


class HybridRetriever:

    def __init__(
        self,
        documents=None,
        lexical=None,
        semantic=None,
        rrf_k=60,
        candidate_count=15,
    ):

        if rrf_k <= 0:
            raise ValueError("Invalid RRF constant.")

        if candidate_count < 1:
            raise ValueError("Invalid candidate count.")

        self.lexical = (
            BM25Retriever(documents)
            if lexical is None
            else lexical
        )

        self.documents = tuple(
            self.lexical.documents
        )

        self.semantic = (
            SemanticRetriever(
                documents=self.documents
            )
            if semantic is None
            else semantic
        )

        self.rrf_k = rrf_k
        self.candidate_count = candidate_count

        self.document_map = {
            document["id"]: document
            for document in self.documents
        }

        self.document_codes = {}

        self.document_tokens = {}

        for document in self.documents:

            source_id = document["id"]

            text = document.get("text", "")

            codes = extract_error_codes(text)

            codes.update(
                code.casefold()
                for code in (
                    document.get("error_codes") or []
                )
                if isinstance(code, str)
            )

            self.document_codes[source_id] = codes

            self.document_tokens[source_id] = set(
                tokenize(text)
            ) | codes

    def search(
        self,
        query,
        top_k=5,
        min_score=0.05,
    ):

        if type(top_k) is not int or top_k < 1:

            raise ValueError(
                "top_k must be a positive integer."
            )

        if not 0 <= min_score <= 1:

            raise ValueError(
                "min_score must be between 0 and 1."
            )

        query_tokens = set(tokenize(query))

        if not query_tokens:
            return []

        query_codes = extract_error_codes(query)

        candidate_count = max(
            top_k,
            self.candidate_count
        )

        lexical_results = self.lexical.search(
            query,
            top_k=candidate_count,
            min_score=0.05,
        )

        semantic_results = self.semantic.search(
            query,
            top_k=candidate_count,
            min_score=0.25,
        )

        scores = {}

        lexical_scores = {}
        semantic_scores = {}

        for rank, result in enumerate(
            lexical_results, start=1
        ):

            source_id = result.source_id

            scores[source_id] = (
                scores.get(source_id, 0.0)
                + 1.0 / (self.rrf_k + rank)
            )

            lexical_scores[source_id] = result.score

        for rank, result in enumerate(
            semantic_results, start=1
        ):

            source_id = result.source_id

            scores[source_id] = (
                scores.get(source_id, 0.0)
                + 1.0 / (self.rrf_k + rank)
            )

            semantic_scores[source_id] = result.score

        exact_matches = {
            source_id
            for source_id, codes in
            self.document_codes.items()
            if query_codes & codes
        }

        for source_id in exact_matches:

            scores.setdefault(
                source_id, 0.0
            )

        # Normalize the RRF ranking signal.
        max_rrf = 2.0 / (
            self.rrf_k + 1
        )

        ranked = []

        for source_id, raw_score in scores.items():

            document = self.document_map[
                source_id
            ]

            exact_match = (
                source_id in exact_matches
            )

            rank_signal = raw_score / max_rrf

            # Preserve score magnitude as a relevance
            # signal rather than using rank alone.
            relevance = max(
                lexical_scores.get(source_id, 0.0),
                semantic_scores.get(source_id, 0.0),
            )

            combined_score = (
                0.40 * rank_signal
                + 0.60 * relevance
            )

            if exact_match:

                combined_score = max(
                    combined_score, 0.80
                )

            combined_score = min(
                1.0,
                combined_score
            )

            if combined_score < min_score:
                continue

            matches = (
                query_tokens
                & self.document_tokens[source_id]
            )

            result = SearchResult(
                source_id=source_id,

                source_type=document[
                    "source_type"
                ],

                module=document.get("module"),

                score=combined_score,

                matched_tokens=tuple(
                    sorted(matches)
                ),

                resolved_by_role=document.get(
                    "resolved_by_role"
                ),

                is_technical=document.get(
                    "is_technical", False
                ),
            )

            ranked.append((
                exact_match,
                result
            ))

        ranked.sort(
            key=lambda pair: (
                -int(pair[0]),
                -pair[1].score,
                pair[1].source_id,
            )
        )

        return [
            result
            for _, result in ranked[:top_k]
        ]

    def search_ticket(
        self,
        ticket,
        top_k=5,
        min_score=0.05,
    ):

        return self.search(
            build_ticket_query(ticket),
            top_k=top_k,
            min_score=min_score,
        )
