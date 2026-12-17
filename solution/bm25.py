import math
from collections import Counter

from .knowledge_base import load_index
from .preprocessing import (
    tokenize,
    build_ticket_query,
)

from .retrieval import SearchResult


class BM25Retriever:

    def __init__(
        self,
        documents=None,
        k1=1.5,
        b=0.75
    ):

        if k1 <= 0:
            raise ValueError("k1 must be positive.")

        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1.")

        self.documents = tuple(
            load_index()
            if documents is None
            else documents
        )

        self.k1 = k1
        self.b = b

        self.term_frequencies = []
        self.document_lengths = []
        self.document_frequencies = Counter()

        for document in self.documents:

            tokens = tokenize(
                document.get("text", "")
            )

            frequencies = Counter(tokens)

            self.term_frequencies.append(
                frequencies
            )

            self.document_lengths.append(
                len(tokens)
            )

            self.document_frequencies.update(
                frequencies.keys()
            )

        self.n_documents = len(
            self.documents
        )

        self.average_length = (
            sum(self.document_lengths)
            / self.n_documents
            if self.n_documents
            else 1.0
        ) or 1.0

        self.idf = {
            term: math.log(
                1 + (
                    self.n_documents - frequency + 0.5
                ) / (
                    frequency + 0.5
                )
            )
            for term, frequency
            in self.document_frequencies.items()
        }

    def raw_score(self, query_tokens, index):

        frequencies = self.term_frequencies[
            index
        ]

        document_length = (
            self.document_lengths[index]
        )

        normalization = self.k1 * (
            1 - self.b
            + self.b
            * document_length
            / self.average_length
        )

        score = 0.0

        for token in query_tokens:

            frequency = frequencies.get(
                token, 0
            )

            if not frequency:
                continue

            score += (
                self.idf[token]
                * frequency
                * (self.k1 + 1)
                / (
                    frequency + normalization
                )
            )

        return score

    def search(
        self,
        query,
        top_k=5,
        min_score=0.05
    ):

        if type(top_k) is not int or top_k < 1:

            raise ValueError(
                "top_k must be a positive integer."
            )

        if not 0 <= min_score <= 1:

            raise ValueError(
                "min_score must be between 0 and 1."
            )

        query_tokens = set(
            tokenize(query)
        )

        if not query_tokens:
            return []

        # Query-specific upper bound for BM25.
        # Keeps scores within the existing 0-1
        # SearchResult interface.
        maximum = sum(
            self.idf.get(token, 0.0)
            * (self.k1 + 1)
            for token in query_tokens
        )

        if maximum <= 0:
            return []

        results = []

        for index, document in enumerate(
            self.documents
        ):

            raw = self.raw_score(
                query_tokens,
                index
            )

            if raw <= 0:
                continue

            score = raw / maximum

            if score < min_score:
                continue

            matched = (
                query_tokens
                & self.term_frequencies[index].keys()
            )

            results.append(
                SearchResult(
                    source_id=document["id"],

                    source_type=document[
                        "source_type"
                    ],

                    module=document.get("module"),

                    score=score,

                    matched_tokens=tuple(
                        sorted(matched)
                    ),

                    resolved_by_role=document.get(
                        "resolved_by_role"
                    ),

                    is_technical=document.get(
                        "is_technical", False
                    ),
                )
            )

        results.sort(
            key=lambda result: (
                -result.score,
                result.source_id,
            )
        )

        return results[:top_k]

    def search_ticket(
        self,
        ticket,
        top_k=5,
        min_score=0.05
    ):

        return self.search(
            build_ticket_query(ticket),
            top_k=top_k,
            min_score=min_score,
        )
