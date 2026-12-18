from .passage_retrieval import PassageRetriever

from .semantic_passages import (
    SemanticPassageRetriever,
)

from .answer_builder import (
    contains_restricted_content,
)


class FusedPassageRetriever:

    def __init__(
        self,
        lexical=None,
        semantic=None,
        semantic_threshold=0.35,
        lexical_threshold=0.18,
        rrf_k=10,
    ):

        self.lexical = (
            PassageRetriever()
            if lexical is None
            else lexical
        )

        self.semantic = (
            SemanticPassageRetriever()
            if semantic is None
            else semantic
        )

        self.semantic_threshold = (
            semantic_threshold
        )

        self.lexical_threshold = (
            lexical_threshold
        )

        self.rrf_k = rrf_k

    def search(self, ticket, top_k=3):

        lexical = self.lexical.search(
            ticket,
            top_k=5,
        )

        semantic = self.semantic.search(
            ticket,
            top_k=5,
        )

        combined = {}

        for method, results in [
            ("lexical", lexical),
            ("semantic", semantic),
        ]:

            for rank, passage in enumerate(
                results,
                start=1,
            ):

                if method == "lexical":

                    score = passage["score"]

                    if score < self.lexical_threshold:
                        continue

                else:

                    score = passage["semantic_score"]

                    if score < self.semantic_threshold:
                        continue

                if contains_restricted_content(
                    passage["symptom"]
                ):

                    continue

                if contains_restricted_content(
                    passage["guidance"]
                ):

                    continue

                key = passage["passage_id"]

                if key not in combined:

                    combined[key] = {
                        **passage,
                        "fusion_score": 0.0,
                        "lexical_score": 0.0,
                        "semantic_score": 0.0,
                        "retrieval_methods": [],
                    }

                entry = combined[key]

                entry[f"{method}_score"] = score

                entry["fusion_score"] += (
                    1 / (self.rrf_k + rank)
                )

                entry[
                    "retrieval_methods"
                ].append(method)

        ranked = sorted(
            combined.values(),

            key=lambda p: (
                -p["fusion_score"],
                -max(
                    p["lexical_score"],
                    p["semantic_score"],
                ),
                p["passage_id"],
            ),
        )

        return ranked[:top_k]
