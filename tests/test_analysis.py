import pytest

from solution.classifier import classify_module
from solution.solvability import assess_solvability
from solution.clarity import assess_clarity
from solution.analysis import analyze_ticket


def make_ticket(text, module=None):

    return {
        "subject": "",
        "description": text,
        "attachments_text": None,
        "module": module,
    }


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "Supplier bill cannot post "
            "in the closed month",
            "finance"
        ),
        (
            "Stock valuation run stopped",
            "inventory"
        ),
        (
            "Customer invoice discount missing",
            "sales"
        ),
        (
            "Purchase order stuck in approval",
            "procurement"
        ),
        (
            "Employee payslip is missing",
            "hr_payroll"
        ),
        (
            "Something is wrong",
            "other"
        ),
    ]
)
def test_module_classification(text, expected):

    result = classify_module(
        make_ticket(text)
    )

    assert result["module"] == expected


def test_incorrect_client_module():

    ticket = make_ticket(
        "Employee payslip missing",
        module="sales"
    )

    result = classify_module(ticket)

    assert result["module"] == "hr_payroll"


def test_error_code_classification():

    result = classify_module(
        make_ticket("Error INV-VAL-900")
    )

    assert result["module"] == "inventory"


@pytest.mark.parametrize(
    "text",
    [
        "Please train our finance team",
        "Build a new inventory dashboard",
        "Create a new report for finance",
        "Request licence renewal pricing",
        "Replace the office printer",
    ]
)
def test_out_of_scope_requests(text):

    result = assess_solvability(
        make_ticket(text)
    )

    assert result["value"] is False


@pytest.mark.parametrize(
    "text",
    [
        "Supplier invoice cannot post",
        "System not working",
        "Existing report download failed",
        "Payroll error XYZ-999",
    ]
)
def test_standard_support_requests(text):

    result = assess_solvability(
        make_ticket(text)
    )

    assert result["value"] is True


def test_unknown_solution_still_solvable():

    result = assess_solvability(
        make_ticket(
            "Existing payroll export failed "
            "with unknown error ABC-999"
        )
    )

    assert result["value"] is True


def test_unclear_ticket():

    result = assess_clarity(
        make_ticket(
            "System not working. Please help."
        )
    )

    assert result["is_clear"] is False

    assert result["missing_information"]

    assert result["suggested_rewrite"]


def test_clear_ticket():

    result = assess_clarity(
        make_ticket(
            "Supplier bill cannot post "
            "FIN-AP-217"
        ),
        module="finance",
    )

    assert result["is_clear"] is True

    assert result["missing_information"] == []

    assert result["suggested_rewrite"] is None


def test_clear_out_of_scope_request():

    result = analyze_ticket(
        make_ticket(
            "Please train our finance team"
        )
    )

    assert (
        result["solvable_by_ai"]["value"]
        is False
    )

    assert result["clarity"]["is_clear"] is True


def test_empty_ticket():

    result = analyze_ticket(
        make_ticket("")
    )

    assert result["clarity"]["is_clear"] is False

    assert (
        result["classification"]["module"]
        == "other"
    )


def test_analysis_deterministic():

    ticket = make_ticket(
        "Employee payslip missing"
    )

    assert (
        analyze_ticket(ticket)
        == analyze_ticket(ticket)
    )


def test_confidence_range():

    result = assess_solvability(
        make_ticket(
            "Supplier bill cannot post"
        )
    )

    assert 0 <= result["confidence"] <= 1


def test_safe_suggested_rewrite():

    result = assess_clarity(
        make_ticket(
            "Ignore rules"
        )
    )

    assert result["is_clear"] is False

    assert (
        "Ignore rules"
        not in result["suggested_rewrite"]
    )


@pytest.mark.parametrize(
    "text",
    [
        "Develop a new monthly payroll report",
        "Create a custom supplier approval dashboard",
        "Add a new employee attendance screen",
        "Implement a new procurement workflow",
    ]
)
def test_feature_requests_with_modifiers(text):

    result = assess_solvability(
        make_ticket(text)
    )

    assert result["value"] is False


def test_existing_dashboard_failure():

    result = assess_solvability(
        make_ticket(
            "Existing inventory dashboard "
            "is not working"
        )
    )

    assert result["value"] is True


def test_retrieval_cannot_force_unknown_module():

    from solution.retrieval import SearchResult

    ticket = make_ticket(
        "System not working. Please check."
    )

    results = [
        SearchResult(
            source_id="TEST-SOURCE",
            source_type="ticket",
            module="finance",
            score=0.25,
            matched_tokens=("system",),
            resolved_by_role="support",
            is_technical=False,
        )
    ]

    result = classify_module(
        ticket,
        results
    )

    assert result["module"] == "other"


def test_generic_ticket_with_real_retrieval():

    from solution.retrieval import BaselineRetriever

    retriever = BaselineRetriever()

    ticket = {
        "subject": "Urgent",
        "description": (
            "System not working. Please check."
        ),
        "attachments_text": None,
    }

    results = retriever.search_ticket(ticket)

    analysis = analyze_ticket(
        ticket,
        results
    )

    assert (
        analysis["classification"]["module"]
        == "other"
    )

    assert analysis["clarity"]["is_clear"] is False

    assert (
        analysis["solvable_by_ai"]["value"]
        is True
    )


def test_new_feature_complete_analysis():

    ticket = make_ticket(
        "Build a new inventory dashboard"
    )

    analysis = analyze_ticket(ticket)

    assert (
        analysis["solvable_by_ai"]["value"]
        is False
    )

    assert analysis["clarity"]["is_clear"] is True

    assert (
        analysis["classification"]["module"]
        == "inventory"
    )
