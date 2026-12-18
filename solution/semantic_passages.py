import numpy as np

from sentence_transformers import SentenceTransformer

from .module_passages import load_module_passages
from .preprocessing import build_ticket_query


class SemanticPassageRetriever:

    def __init__(
        self,
        model_name="all-MiniLM-L6-v2",
    ):

        self.passages = load_module_passages()

        self.model = SentenceTransformer(
            model_name,
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
        )

        documents = [
            p["symptom"] + ". " + p["guidance"]
            for p in self.passages
        ]

        self.embeddings = self.model.encode(
            documents,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def search(self, ticket, top_k=3):

        query = build_ticket_query(ticket)

        if not query.strip():
            return []

        embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]

        scores = self.embeddings @ embedding

        indices = np.argsort(-scores)

        results = []

        for index in indices[:top_k]:

            score = float(scores[index])

            if not np.isfinite(score):
                continue

            results.append({
                **self.passages[index],
                "semantic_score": round(score, 4),
            })

        return results
