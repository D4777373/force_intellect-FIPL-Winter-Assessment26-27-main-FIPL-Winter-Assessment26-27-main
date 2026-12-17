import json
from pathlib import Path

import pytest

from solution import knowledge_base as kb


ROOT = Path(__file__).resolve().parent.parent

PAST = ROOT / "data/tickets/past_tickets.json"
PRACTICE = ROOT / "data/tickets/practice_tickets.json"


def test_historical_ticket_count():
    tickets = kb.load_past_tickets(PAST)

    assert len(tickets) == 60


def test_unique_ticket_ids():
    tickets = kb.load_past_tickets(PAST)

    ids = [ticket["ticket_id"] for ticket in tickets]

    assert len(ids) == len(set(ids))


def test_practice_data_rejected():
    with pytest.raises(ValueError):
        kb.load_past_tickets(PRACTICE)


def test_module_notes():
    notes = kb.load_module_notes()

    assert len(notes) == 5

    assert {note["id"] for note in notes} == {
        "MOD-FINANCE",
        "MOD-INVENTORY",
        "MOD-SALES",
        "MOD-PROCUREMENT",
        "MOD-HR_PAYROLL",
    }


def test_index_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(
        kb, "INDEX_DIR", tmp_path / "index"
    )

    metadata = kb.build_index(PAST)

    assert metadata["historical_tickets"] == 60
    assert metadata["module_notes"] == 5
    assert metadata["search_documents"] == 65
    assert metadata["restricted_solutions"] == 10


def test_private_solution_separation(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        kb, "INDEX_DIR", tmp_path / "index"
    )

    kb.build_index(PAST)

    public = kb.load_public_solutions()
    private = kb.load_private_solutions()

    for ticket_id, technical in private.items():

        assert public[ticket_id]["summary"] == (
            "This issue requires investigation "
            "by the technical team."
        )

        assert technical["solution"] not in json.dumps(
            public[ticket_id]
        )

        for step in technical["resolution_steps"]:
            assert step not in public[ticket_id]["steps"]


def test_index_is_repeatable(tmp_path, monkeypatch):
    index_dir = tmp_path / "index"

    monkeypatch.setattr(
        kb, "INDEX_DIR", index_dir
    )

    kb.build_index(PAST)

    before = {
        path.name: path.read_bytes()
        for path in index_dir.glob("*.json")
    }

    kb.build_index(PAST)

    after = {
        path.name: path.read_bytes()
        for path in index_dir.glob("*.json")
    }

    assert before == after


def test_index_permissions(tmp_path, monkeypatch):
    index_dir = tmp_path / "index"

    monkeypatch.setattr(
        kb, "INDEX_DIR", index_dir
    )

    kb.build_index(PAST)

    assert index_dir.stat().st_mode & 0o777 == 0o700

    for path in index_dir.glob("*.json"):
        assert path.stat().st_mode & 0o777 == 0o600
