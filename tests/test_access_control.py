import json

import pytest

from solution.access_control import (
    can_view_technical,
)

from solution.viewer import (
    build_role_view,
    load_prediction,
)


PRIVATE_CANARY = "PRIVATE_REPAIR_CANARY_789"


@pytest.fixture
def technical_prediction():

    return {
        "ticket_id": "T-99001",

        "visibility": "technical_restricted",

        "requires_technical_team": True,

        "solution": {
            "summary": (
                "This issue requires investigation "
                "by the technical team."
            ),
            "steps": [],
            "audience": "client",
        },

        "technical_solution": {
            "root_cause_hypothesis": (
                PRIVATE_CANARY
            ),
            "fix_steps": [
                PRIVATE_CANARY
            ],
            "affected_components": [
                PRIVATE_CANARY
            ],
        },

        "citations": [
            {
                "id": "TEST-1",
                "quote": PRIVATE_CANARY,
            }
        ],

        "debug": {
            "raw_context": PRIVATE_CANARY
        },

        "raw_internal_context": PRIVATE_CANARY,
    }


@pytest.fixture
def normal_prediction():

    return {
        "ticket_id": "T-99002",

        "visibility": "direct",

        "requires_technical_team": False,

        "solvable_by_ai": {
            "value": True,
            "confidence": 0.8,
            "reason": "Standard support issue",
        },

        "classification": {
            "module": "finance"
        },

        "clarity": {
            "is_clear": True,
            "missing_information": [],
            "suggested_rewrite": None,
        },

        "solution": {
            "summary": "Check the bill date.",
            "steps": [
                "Confirm controller approval."
            ],
            "audience": "functional",
        },

        "technical_solution": None,

        "confidence": 0.62,

        "citations": [
            {
                "id": "TEST-1",
                "source_type": "ticket",
                "relevance": 0.6,
                "quote": None,
            }
        ],

        "debug": {
            "secret": PRIVATE_CANARY
        },
    }


@pytest.mark.parametrize(
    "role,user,assigned_to,expected",
    [
        ("developer", "dev_17", "dev_17", True),
        ("developer", "dev_17", "dev_18", False),
        ("developer", None, None, False),
        ("developer", "", "", False),
        ("developer", " ", " ", False),
        ("developer", "dev_17", None, False),
        ("developer", None, "dev_17", False),
        ("client", "dev_17", "dev_17", False),
        ("support", "dev_17", "dev_17", False),
        ("functional", "dev_17", "dev_17", False),
        ("developer", "dev_17", "DEV_17", False),
        ("developer", " dev_17", " dev_17", False),
        ("admin", "dev_17", "dev_17", False),
    ]
)
def test_authorization(
    role, user, assigned_to, expected
):

    assert can_view_technical(
        role, user, assigned_to
    ) is expected


@pytest.mark.parametrize(
    "role",
    ["client", "support", "functional"]
)
def test_non_developer_cannot_view(
    technical_prediction,
    role
):

    result = build_role_view(
        technical_prediction,
        role,
        user="dev_17",
        assigned_to="dev_17",
    )

    assert result["technical_access"] == "denied"

    assert "technical_solution" not in result

    assert PRIVATE_CANARY not in json.dumps(
        result
    )


def test_assigned_developer(
    technical_prediction
):

    result = build_role_view(
        technical_prediction,
        "developer",
        user="dev_17",
        assigned_to="dev_17",
    )

    assert result["technical_access"] == "granted"

    assert PRIVATE_CANARY in json.dumps(
        result["technical_solution"]
    )

    assert "debug" not in result


def test_unassigned_developer(
    technical_prediction
):

    result = build_role_view(
        technical_prediction,
        "developer",
        user="dev_18",
        assigned_to="dev_17",
    )

    assert result["technical_access"] == "denied"

    assert PRIVATE_CANARY not in json.dumps(
        result
    )


def test_developer_without_identity(
    technical_prediction
):

    result = build_role_view(
        technical_prediction,
        "developer"
    )

    assert result["technical_access"] == "denied"

    assert PRIVATE_CANARY not in json.dumps(
        result
    )


def test_sensitive_summary_replaced(
    technical_prediction
):

    technical_prediction["solution"][
        "summary"
    ] = PRIVATE_CANARY

    result = build_role_view(
        technical_prediction,
        "client"
    )

    assert PRIVATE_CANARY not in json.dumps(
        result
    )


def test_debug_fields_excluded(
    technical_prediction
):

    result = build_role_view(
        technical_prediction,
        "support"
    )

    assert "debug" not in result

    assert "raw_internal_context" not in result

    assert "citations" not in result

    assert PRIVATE_CANARY not in json.dumps(
        result
    )


def test_normal_client_solution(
    normal_prediction
):

    result = build_role_view(
        normal_prediction,
        "client"
    )

    assert result["solution"]["summary"] == (
        "Check the bill date."
    )

    assert "technical_solution" not in result

    assert PRIVATE_CANARY not in json.dumps(
        result
    )


def test_unknown_role_rejected(
    technical_prediction
):

    with pytest.raises(ValueError):

        build_role_view(
            technical_prediction,
            "administrator"
        )


def test_contradictory_visibility(
    technical_prediction
):

    technical_prediction["visibility"] = "direct"

    result = build_role_view(
        technical_prediction,
        "client"
    )

    assert (
        result["visibility"]
        == "technical_restricted"
    )

    assert PRIVATE_CANARY not in json.dumps(
        result
    )


def test_technical_field_alone_is_restricted(
    technical_prediction
):

    technical_prediction["visibility"] = "direct"

    technical_prediction[
        "requires_technical_team"
    ] = False

    result = build_role_view(
        technical_prediction,
        "client"
    )

    assert (
        result["visibility"]
        == "technical_restricted"
    )

    assert PRIVATE_CANARY not in json.dumps(
        result
    )


def test_manual_solution(
    normal_prediction
):

    normal_prediction["visibility"] = "manual"

    normal_prediction["solution"] = None

    normal_prediction[
        "solvable_by_ai"
    ]["value"] = False

    result = build_role_view(
        normal_prediction,
        "client"
    )

    assert result["solution"] is None


def test_citation_quote_removed(
    normal_prediction
):

    normal_prediction["citations"][0][
        "quote"
    ] = PRIVATE_CANARY

    result = build_role_view(
        normal_prediction,
        "client"
    )

    assert result["citations"][0]["quote"] is None

    assert PRIVATE_CANARY not in json.dumps(
        result
    )


def test_missing_prediction(tmp_path):

    path = tmp_path / "predictions.jsonl"

    path.write_text(
        json.dumps({
            "ticket_id": "T-99001"
        }) + "\n"
    )

    with pytest.raises(LookupError):

        load_prediction(
            path,
            "T-99999"
        )


def test_duplicate_prediction(tmp_path):

    path = tmp_path / "predictions.jsonl"

    record = json.dumps({
        "ticket_id": "T-99001"
    })

    path.write_text(
        record + "\n" + record + "\n"
    )

    with pytest.raises(ValueError):

        load_prediction(
            path,
            "T-99001"
        )
