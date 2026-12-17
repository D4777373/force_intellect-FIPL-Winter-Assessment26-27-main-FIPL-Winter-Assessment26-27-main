import math

import numpy as np
import torch

from sentence_transformers import SentenceTransformer

from .knowledge_base import load_index

from .preprocessing import (
    tokenize,
    build_ticket_query,
)

from .retrieval import SearchResult


EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


class SemanticRetriever:

    def __init__(
        self,
        documents=None,
        model=None,
        local_files_only=True,
        cpu_threads=4,
    ):

        self.documents = tuple(
            load_index()
            if documents is None
            else documents
        )

        torch.set_num_threads(cpu_threads)

        self.model = (
            SentenceTransformer(
                EMBEDDING_MODEL,
                device="cpu",
                trust_remote_code=False,
                local_files_only=local_files_only,
            )
            if model is None
            else model
        )

        self.document_tokens = [
            set(tokenize(document.get("text", "")))
            for document in self.documents
        ]

        texts = [
            document.get("text", "")
            for document in self.documents
        ]

        if texts:

            self.embeddings = np.asarray(
                self.model.encode(
                    texts,
                    batch_size=16,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )

            if not np.isfinite(self.embeddings).all():

                raise ValueError(
                    "Invalid document embeddings."
                )

        else:

            self.embeddings = None

    def search(
        self,
        query,
        top_k=5,
        min_score=0.25,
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

        if self.embeddings is None:
            return []

        query_embedding = np.asarray(
            self.model.encode(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0],
            dtype=np.float32,
        )

        if not np.isfinite(query_embedding).all():

            raise ValueError(
                "Invalid query embedding."
            )

        similarities = (
            self.embeddings @ query_embedding
        )

        results = []

        for index, similarity in enumerate(
            similarities
        ):

            if not math.isfinite(float(similarity)):
                continue

            score = max(
                0.0,
                min(1.0, float(similarity))
            )

            if score <= 0 or score < min_score:
                continue

            document = self.documents[index]

            matched_tokens = (
                query_tokens
                & self.document_tokens[index]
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
                        sorted(matched_tokens)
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
        min_score=0.25,
    ):

        return self.search(
            build_ticket_query(ticket),
            top_k=top_k,
            min_score=min_score,
        )
