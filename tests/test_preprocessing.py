from solution.preprocessing import (
    normalize_text,
    tokenize,
    token_set,
    build_ticket_query,
)


def test_normalize_text():
    assert normalize_text(
        "  Stock   Valuation  "
    ) == "stock valuation"


def test_remove_stop_words():
    assert tokenize(
        "Please check the stock"
    ) == ["check", "stock"]


def test_preserve_error_codes():
    tokens = tokenize(
        "Error INV-VAL-900 occurred"
    )

    assert "inv-val-900" in tokens


def test_preserve_configuration_keys():
    tokens = tokenize(
        "Check VAL_LOCK"
    )

    assert "val_lock" in tokens


def test_preserve_negation():
    tokens = tokenize(
        "Stock is not available"
    )

    assert "not" in tokens


def test_empty_input():
    assert tokenize("") == []
    assert tokenize(None) == []


def test_unique_tokens():
    assert token_set(
        "stock stock valuation"
    ) == {"stock", "valuation"}


def test_build_ticket_query():

    ticket = {
        "subject": "Payment issue",
        "description": "Invoice cannot post",
        "attachments_text": "FIN-AP-217",
        "module": "inventory",
        "client_id": "C-123",
    }

    query = build_ticket_query(ticket)

    assert "Payment issue" in query
    assert "Invoice cannot post" in query
    assert "FIN-AP-217" in query

    assert "inventory" not in query
    assert "C-123" not in query


def test_null_attachment():

    ticket = {
        "subject": "Payment issue",
        "description": "Cannot post invoice",
        "attachments_text": None,
    }

    query = build_ticket_query(ticket)

    assert "None" not in query
