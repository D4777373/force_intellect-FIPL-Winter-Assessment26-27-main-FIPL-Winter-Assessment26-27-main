import pytest

from pathlib import Path

from solution import knowledge_base as kb

from solution.retrieval import (
    BaselineRetriever,
    jaccard_similarity,
)


ROOT = Path(__file__).resolve().parent.parent

PAST_TICKETS = (
    ROOT / "data/tickets/past_tickets.json"
)


@pytest.fixture
def retriever(tmp_path, monkeypatch):

    monkeypatch.setattr(
        kb,
        "INDEX_DIR",
        tmp_path / "index"
    )

    kb.build_index(PAST_TICKETS)

    return BaselineRetriever(
        kb.load_index()
    )


def test_identical_token_sets():

    assert jaccard_similarity(
        {"stock", "valuation"},
        {"stock", "valuation"}
    ) == 1.0


def test_partial_token_overlap():

    score = jaccard_similarity(
        {"stock", "valuation"},
        {"stock", "inventory"}
    )

    assert score == pytest.approx(1 / 3)


def test_no_token_overlap():

    assert jaccard_similarity(
        {"stock"},
        {"payroll"}
    ) == 0.0


def test_empty_token_sets():

    assert jaccard_similarity(
        set(),
        {"stock"}
    ) == 0.0


def test_index_document_count(retriever):

    assert len(retriever.documents) == 65


def test_inventory_retrieval(retriever):

    results = retriever.search(
        "Stock value run stopped INV-VAL-900"
    )

    source_ids = [
        result.source_id
        for result in results
    ]

    assert "T-10002" in source_ids


def test_finance_retrieval(retriever):

    results = retriever.search(
        "Old month bill cannot post FIN-AP-217"
    )

    source_ids = [
        result.source_id
        for result in results
    ]

    assert "T-10001" in source_ids


def test_empty_query(retriever):

    assert retriever.search("") == []


def test_unrelated_query(retriever):

    results = retriever.search(
        "quantum astronomy telescope"
    )

    assert results == []


def test_top_k_limit(retriever):

    results = retriever.search(
        "stock inventory delivery",
        top_k=2
    )

    assert len(results) <= 2


def test_descending_score_order(retriever):

    results = retriever.search(
        "stock valuation inventory"
    )

    scores = [
        result.score
        for result in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_deterministic_results(retriever):

    query = "stock value run stopped"

    first = retriever.search(query)
    second = retriever.search(query)

    assert first == second


def test_valid_citation_ids(retriever):

    valid_ids = {
        document["id"]
        for document in retriever.documents
    }

    results = retriever.search(
        "supplier bill invoice"
    )

    for result in results:
        assert result.source_id in valid_ids


def test_retrieval_excludes_private_fields(
    retriever
):

    results = retriever.search(
        "Stock value run stopped INV-VAL-900"
    )

    assert results

    for result in results:

        assert not hasattr(result, "solution")
        assert not hasattr(result, "root_cause")

        assert not hasattr(
            result,
            "resolution_steps"
        )

        assert not hasattr(
            result,
            "technical_solution"
        )


def test_attachment_based_retrieval(retriever):

    ticket = {
        "subject": "",
        "description": "",
        "attachments_text": (
            "Stock value run INV-VAL-900"
        ),
    }

    results = retriever.search_ticket(ticket)

    assert any(
        result.source_id == "T-10002"
        for result in results
    )


def test_invalid_top_k(retriever):

    with pytest.raises(ValueError):
        retriever.search("stock", top_k=0)


def test_invalid_minimum_score(retriever):

    with pytest.raises(ValueError):
        retriever.search(
            "stock",
            min_score=1.5
        )
