import numpy as np
import pytest

from solution.semantic import SemanticRetriever
from solution.hybrid import (
    HybridRetriever,
    extract_error_codes,
)


class FakeEmbeddingModel:
    """
    Deterministic embeddings for unit tests.
    No network connection or model download.
    """

    def encode(self, texts, **kwargs):

        vectors = []

        for text in texts:

            text = text.casefold()

            if "salary" in text or "payslip" in text:

                vector = [1.0, 0.0, 0.0]

            elif "stock" in text or "inventory" in text:

                vector = [0.0, 1.0, 0.0]

            else:

                vector = [0.0, 0.0, 1.0]

            vectors.append(vector)

        return np.asarray(
            vectors,
            dtype=np.float32
        )


@pytest.fixture
def documents():

    return [
        {
            "id": "TEST-A",
            "source_type": "ticket",
            "module": "hr_payroll",
            "text": "Payslip export failed",
            "error_codes": [],
            "is_technical": False,
        },
        {
            "id": "TEST-B",
            "source_type": "ticket",
            "module": "inventory",
            "text": "Stock valuation failed",
            "error_codes": ["INV-VAL-900"],
            "is_technical": True,
        },
        {
            "id": "TEST-C",
            "source_type": "module_note",
            "module": "finance",
            "text": "Accounting period closed",
            "error_codes": [],
            "is_technical": False,
        },
    ]


@pytest.fixture
def semantic(documents):

    return SemanticRetriever(
        documents=documents,
        model=FakeEmbeddingModel(),
    )


@pytest.fixture
def hybrid(documents, semantic):

    return HybridRetriever(
        documents=documents,
        semantic=semantic,
    )


def test_semantic_paraphrase(semantic):

    results = semantic.search(
        "Salary statement unavailable"
    )

    assert results[0].source_id == "TEST-A"


def test_semantic_scores_in_range(semantic):

    results = semantic.search(
        "Inventory stock"
    )

    assert results

    assert all(
        0 <= result.score <= 1
        for result in results
    )


def test_semantic_empty_query(semantic):

    assert semantic.search("") == []


def test_semantic_determinism(semantic):

    assert semantic.search("Stock valuation") == (
        semantic.search("Stock valuation")
    )


def test_semantic_top_k(semantic):

    assert len(
        semantic.search("Stock", top_k=1)
    ) <= 1


def test_semantic_invalid_top_k(semantic):

    with pytest.raises(ValueError):

        semantic.search("Stock", top_k=0)


def test_semantic_invalid_threshold(semantic):

    with pytest.raises(ValueError):

        semantic.search(
            "Stock",
            min_score=1.5
        )


def test_semantic_empty_index():

    retriever = SemanticRetriever(
        documents=[],
        model=FakeEmbeddingModel(),
    )

    assert retriever.search("Stock") == []


def test_extract_error_codes():

    assert extract_error_codes(
        "Failed with INV-VAL-900."
    ) == {"inv-val-900"}


def test_hybrid_exact_code_priority(hybrid):

    results = hybrid.search(
        "Salary problem INV-VAL-900"
    )

    assert results[0].source_id == "TEST-B"


def test_hybrid_metadata_code_match(hybrid):

    results = hybrid.search(
        "INV-VAL-900"
    )

    assert results[0].source_id == "TEST-B"

    assert (
        "inv-val-900"
        in results[0].matched_tokens
    )


def test_hybrid_semantic_candidate(hybrid):

    results = hybrid.search(
        "Salary statement unavailable"
    )

    assert "TEST-A" in {
        result.source_id
        for result in results
    }


def test_hybrid_deterministic(hybrid):

    assert hybrid.search("Stock valuation") == (
        hybrid.search("Stock valuation")
    )


def test_hybrid_empty_query(hybrid):

    assert hybrid.search("") == []


def test_hybrid_scores_in_range(hybrid):

    results = hybrid.search(
        "Stock valuation"
    )

    assert all(
        0 <= result.score <= 1
        for result in results
    )


def test_hybrid_top_k(hybrid):

    assert len(
        hybrid.search(
            "Stock valuation",
            top_k=1
        )
    ) <= 1


def test_hybrid_no_duplicate_sources(hybrid):

    results = hybrid.search(
        "Stock valuation"
    )

    ids = [
        result.source_id
        for result in results
    ]

    assert len(ids) == len(set(ids))


def test_hybrid_private_fields_excluded(hybrid):

    results = hybrid.search(
        "INV-VAL-900"
    )

    for result in results:

        assert not hasattr(
            result, "resolution_steps"
        )

        assert not hasattr(
            result, "root_cause"
        )

        assert not hasattr(
            result, "solution"
        )


def test_hybrid_invalid_top_k(hybrid):

    with pytest.raises(ValueError):

        hybrid.search("Stock", top_k=0)
