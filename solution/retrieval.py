from dataclasses import dataclass

from .knowledge_base import load_index

from .preprocessing import (
    token_set,
    build_ticket_query,
)


DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.05


@dataclass(frozen=True)
class SearchResult:
    """
    Retrieval metadata for one knowledge source.

    Does not contain technical repair instructions.
    """

    source_id: str
    source_type: str
    module: str | None
    score: float
    matched_tokens: tuple[str, ...]
    resolved_by_role: str | None
    is_technical: bool


def jaccard_similarity(tokens_a, tokens_b):
    """
    Calculate Jaccard similarity between two sets.
    """
    tokens_a = set(tokens_a)
    tokens_b = set(tokens_b)

    if not tokens_a or not tokens_b:
        return 0.0

    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b

    return len(intersection) / len(union)


class BaselineRetriever:
    """
    V0 lexical retrieval engine.

    Uses token overlap rather than embeddings
    or external AI services.
    """

    def __init__(self, documents=None):

        if documents is None:
            documents = load_index()

        self.documents = tuple(documents)

        # Precompute document tokens once.
        self.indexed_documents = tuple(
            (
                document,
                token_set(document.get("text", ""))
            )
            for document in self.documents
        )

    def search(
        self,
        query,
        top_k=DEFAULT_TOP_K,
        min_score=DEFAULT_MIN_SCORE
    ):

        if type(top_k) is not int or top_k < 1:
            raise ValueError(
                "top_k must be a positive integer."
            )

        if not 0 <= min_score <= 1:
            raise ValueError(
                "min_score must be between 0 and 1."
            )

        query_tokens = token_set(query)

        if not query_tokens:
            return []

        results = []

        for document, document_tokens in (
            self.indexed_documents
        ):

            score = jaccard_similarity(
                query_tokens,
                document_tokens
            )

            if score <= 0 or score < min_score:
                continue

            matched_tokens = tuple(
                sorted(
                    query_tokens & document_tokens
                )
            )

            results.append(
                SearchResult(
                    source_id=document["id"],

                    source_type=document[
                        "source_type"
                    ],

                    module=document.get("module"),

                    score=score,

                    matched_tokens=matched_tokens,

                    resolved_by_role=document.get(
                        "resolved_by_role"
                    ),

                    is_technical=document.get(
                        "is_technical", False
                    ),
                )
            )

        # Stable ordering for repeatable results.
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
        top_k=DEFAULT_TOP_K,
        min_score=DEFAULT_MIN_SCORE
    ):

        query = build_ticket_query(ticket)

        return self.search(
            query=query,
            top_k=top_k,
            min_score=min_score,
        )
