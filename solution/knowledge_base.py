import json
import os
import tempfile
from pathlib import Path

from .config import (
    MODULES_DIR,
    INDEX_DIR,
    VALID_MODULES,
)

from .schemas import validate_ticket


INPUT_FIELDS = {
    "ticket_id",
    "created_at",
    "client_id",
    "priority",
    "module",
    "subject",
    "description",
    "attachments_text",
}

VALID_RESOLVER_ROLES = {
    "support",
    "functional",
    "developer",
}


def read_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):
    """
    Write JSON atomically with restrictive permissions.
    """
    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
        mode=0o700
    )

    fd, temporary_path = tempfile.mkstemp(
        dir=path.parent
    )

    try:
        with os.fdopen(
            fd, "w", encoding="utf-8"
        ) as file:
            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )
            file.write("\n")

        os.chmod(temporary_path, 0o600)
        os.replace(temporary_path, path)

    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def load_past_tickets(path):
    records = read_json(path)

    if not isinstance(records, list):
        raise ValueError(
            "Historical tickets must be a JSON list."
        )

    seen_ids = set()

    for record in records:
        if not isinstance(record, dict):
            raise ValueError(
                "Invalid historical ticket."
            )

        # Prevent accidental indexing of practice data.
        if "input" in record or "gold" in record:
            raise ValueError(
                "Evaluation records cannot be indexed."
            )

        ticket_input = {
            key: value
            for key, value in record.items()
            if key in INPUT_FIELDS
        }

        validate_ticket(ticket_input)

        ticket_id = record["ticket_id"]

        if ticket_id in seen_ids:
            raise ValueError(
                f"Duplicate ticket ID: {ticket_id}"
            )

        seen_ids.add(ticket_id)

        role = record.get("resolved_by_role")

        if role not in VALID_RESOLVER_ROLES:
            raise ValueError(
                f"Invalid resolver role for {ticket_id}"
            )

        for field in ("root_cause", "solution"):
            if not isinstance(record.get(field), str):
                raise ValueError(
                    f"Invalid {field} for {ticket_id}"
                )

        steps = record.get("resolution_steps")

        if not isinstance(steps, list) or not all(
            isinstance(step, str) for step in steps
        ):
            raise ValueError(
                f"Invalid resolution steps for {ticket_id}"
            )

    return sorted(
        records,
        key=lambda record: record["ticket_id"]
    )


def load_module_notes():
    notes = []

    for path in sorted(MODULES_DIR.glob("*.txt")):
        module = path.stem

        if module not in VALID_MODULES:
            continue

        if module == "other":
            continue

        notes.append({
            "id": f"MOD-{module.upper()}",
            "source_type": "module_note",
            "module": module,
            "text": path.read_text(
                encoding="utf-8"
            ).strip(),
        })

    return notes


def build_index(tickets_path):
    tickets = load_past_tickets(tickets_path)
    notes = load_module_notes()

    search_documents = []
    public_solutions = {}
    private_solutions = {}

    for ticket in tickets:
        ticket_id = ticket["ticket_id"]
        role = ticket["resolved_by_role"]

        is_technical = role == "developer"

        # Search only the original issue description.
        # Never include developer repair instructions.
        search_text = "\n".join(
            str(value)
            for value in [
                ticket.get("subject"),
                ticket.get("description"),
                ticket.get("attachments_text"),
            ]
            if value
        )

        search_documents.append({
            "id": ticket_id,
            "source_type": "ticket",
            "module": ticket.get("module"),
            "text": search_text,
            "error_codes": ticket.get(
                "error_codes", []
            ),
            "config_keys": ticket.get(
                "config_keys", []
            ),
            "resolved_by_role": role,
            "is_technical": is_technical,
        })

        if is_technical:

            private_solutions[ticket_id] = {
                "root_cause": ticket["root_cause"],
                "solution": ticket["solution"],
                "resolution_steps": ticket[
                    "resolution_steps"
                ],
            }

            public_solutions[ticket_id] = {
                "summary": (
                    "This issue requires investigation "
                    "by the technical team."
                ),
                "steps": [
                    "Contact the support team "
                    "for further assistance."
                ],
                "audience": "client",
            }

        else:
            # Candidate content; later answer generation
            # must check relevance and disclosure safety.
            public_solutions[ticket_id] = {
                "summary": ticket["solution"],
                "steps": ticket["resolution_steps"],
                "audience": role,
            }

    for note in notes:
        search_documents.append({
            **note,
            "error_codes": [],
            "config_keys": [],
            "resolved_by_role": None,
            "is_technical": False,
        })

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True,
        mode=0o700
    )

    INDEX_DIR.chmod(0o700)

    write_json(
        INDEX_DIR / "search_documents.json",
        search_documents
    )

    write_json(
        INDEX_DIR / "public_solutions.json",
        public_solutions
    )

    write_json(
        INDEX_DIR / "private_solutions.json",
        private_solutions
    )

    metadata = {
        "index_version": "1.0",
        "historical_tickets": len(tickets),
        "module_notes": len(notes),
        "search_documents": len(search_documents),
        "public_solutions": len(public_solutions),
        "restricted_solutions": len(private_solutions),
    }

    write_json(
        INDEX_DIR / "metadata.json",
        metadata
    )

    return metadata


def load_index():
    return read_json(
        INDEX_DIR / "search_documents.json"
    )


def load_public_solutions():
    return read_json(
        INDEX_DIR / "public_solutions.json"
    )


def load_private_solutions():
    return read_json(
        INDEX_DIR / "private_solutions.json"
    )
