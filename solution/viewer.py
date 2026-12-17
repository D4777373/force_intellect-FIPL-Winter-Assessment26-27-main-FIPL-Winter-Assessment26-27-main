import json
from pathlib import Path

from .access_control import (
    can_view_technical,
    validate_role,
)

from .answer_builder import (
    is_safe_public_solution,
    no_evidence_solution,
)

from .schemas import validate_prediction


TECHNICAL_PUBLIC_SUMMARY = (
    "This issue requires investigation "
    "by the technical team."
)


def public_solution_view(solution):

    if solution is None:
        return None

    if not is_safe_public_solution(solution):
        return no_evidence_solution()

    return {
        "summary": solution["summary"],
        "steps": list(solution["steps"]),
        "audience": solution["audience"],
    }


def technical_solution_view(solution):

    if not isinstance(solution, dict):
        return None

    result = {
        "root_cause_hypothesis": solution[
            "root_cause_hypothesis"
        ],
        "fix_steps": list(
            solution["fix_steps"]
        ),
    }

    if "affected_components" in solution:

        result["affected_components"] = list(
            solution["affected_components"]
        )

    return result


def build_role_view(
    prediction,
    role,
    user=None,
    assigned_to=None
):

    validate_role(role)

    authorized = can_view_technical(
        role,
        user,
        assigned_to
    )

    # Treat contradictory restriction signals
    # conservatively.
    restricted = (
        prediction.get("visibility")
        == "technical_restricted"

        or prediction.get(
            "requires_technical_team"
        ) is True

        or prediction.get(
            "technical_solution"
        ) is not None
    )

    visibility = prediction.get(
        "visibility"
    )

    # Explicit allowlist: do not copy the
    # complete prediction into the viewer.
    view = {
        "ticket_id": prediction["ticket_id"],

        "visibility": (
            "technical_restricted"
            if restricted
            else visibility
        ),

        "requires_technical_team": restricted,
    }

    if restricted:

        # Never trust a stored summary or citation
        # quotation for a restricted ticket.
        # Use a fixed safe response instead.
        view["solution"] = {
            "summary": TECHNICAL_PUBLIC_SUMMARY,
            "steps": [],
            "audience": "client",
        }

        if authorized:

            view["technical_solution"] = (
                technical_solution_view(
                    prediction.get(
                        "technical_solution"
                    )
                )
            )

            view["technical_access"] = "granted"

        else:

            view["technical_access"] = "denied"

        return view

    # Public fields for non-technical tickets.
    solvability = prediction["solvable_by_ai"]
    clarity = prediction["clarity"]

    view["solvable_by_ai"] = {
        "value": solvability["value"],
        "confidence": solvability["confidence"],
        "reason": solvability["reason"],
    }

    view["classification"] = {
        "module": prediction[
            "classification"
        ]["module"]
    }

    view["clarity"] = {
        "is_clear": clarity["is_clear"],
        "missing_information": list(
            clarity["missing_information"]
        ),
        "suggested_rewrite": clarity[
            "suggested_rewrite"
        ],
    }

    if visibility == "manual":

        view["solution"] = None

    else:

        view["solution"] = public_solution_view(
            prediction.get("solution")
        )

    view["confidence"] = prediction[
        "confidence"
    ]

    view["citations"] = [
        {
            "id": citation["id"],
            "source_type": citation.get(
                "source_type"
            ),
            "relevance": citation.get(
                "relevance"
            ),
            "quote": None,
        }
        for citation in prediction.get(
            "citations", []
        )
    ]

    return view


def load_prediction(
    predictions_path,
    ticket_id
):

    matches = []

    with Path(predictions_path).open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            prediction = json.loads(line)

            if not isinstance(prediction, dict):

                raise ValueError(
                    "Invalid prediction record."
                )

            if prediction.get(
                "ticket_id"
            ) == ticket_id:

                matches.append(prediction)

    if not matches:

        raise LookupError(
            "Ticket prediction not found."
        )

    if len(matches) != 1:

        raise ValueError(
            "Duplicate prediction ticket ID."
        )

    prediction = matches[0]

    # Validate the selected internal prediction
    # against the official assessment schema.
    validate_prediction(prediction)

    return prediction


def view_ticket(
    predictions_path,
    ticket_id,
    role,
    user=None,
    assigned_to=None
):

    prediction = load_prediction(
        predictions_path,
        ticket_id
    )

    return build_role_view(
        prediction,
        role,
        user,
        assigned_to,
    )
