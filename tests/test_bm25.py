import pytest

from solution.bm25 import BM25Retriever


@pytest.fixture(scope="module")
def retriever():

    return BM25Retriever()


def test_document_count(retriever):

    assert len(retriever.documents) == 65


def test_empty_query(retriever):

    assert retriever.search("") == []


def test_unrelated_query(retriever):

    assert retriever.search(
        "quantum astronomy telescope"
    ) == []


def test_inventory_retrieval(retriever):

    results = retriever.search(
        "Stock value run stopped INV-VAL-900"
    )

    assert "T-10002" in {
        item.source_id
        for item in results
    }


def test_finance_retrieval(retriever):

    results = retriever.search(
        "Old month bill cannot post FIN-AP-217"
    )

    assert "T-10001" in {
        item.source_id
        for item in results
    }


def test_scores_in_range(retriever):

    results = retriever.search(
        "Inventory stock valuation error"
    )

    assert results

    assert all(
        0 <= item.score <= 1
        for item in results
    )


def test_descending_order(retriever):

    results = retriever.search(
        "Supplier invoice cannot post"
    )

    scores = [
        item.score for item in results
    ]

    assert scores == sorted(
        scores, reverse=True
    )


def test_deterministic_results(retriever):

    query = "Customer invoice discount"

    assert retriever.search(query) == (
        retriever.search(query)
    )


def test_top_k(retriever):

    results = retriever.search(
        "Inventory stock",
        top_k=2
    )

    assert len(results) <= 2


def test_invalid_top_k(retriever):

    with pytest.raises(ValueError):

        retriever.search(
            "stock", top_k=0
        )


def test_invalid_min_score(retriever):

    with pytest.raises(ValueError):

        retriever.search(
            "stock", min_score=1.5
        )


def test_no_private_fields(retriever):

    results = retriever.search(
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


def test_empty_index():

    retriever = BM25Retriever(
        documents=[]
    )

    assert retriever.search(
        "inventory"
    ) == []


def test_rare_term_has_higher_weight():

    documents = [
        {
            "id": "A",
            "source_type": "ticket",
            "text": "error stock",
        },
        {
            "id": "B",
            "source_type": "ticket",
            "text": "error invoice",
        },
        {
            "id": "C",
            "source_type": "ticket",
            "text": "error payroll",
        },
    ]

    retriever = BM25Retriever(
        documents=documents
    )

    assert (
        retriever.idf["payroll"]
        > retriever.idf["error"]
    )
