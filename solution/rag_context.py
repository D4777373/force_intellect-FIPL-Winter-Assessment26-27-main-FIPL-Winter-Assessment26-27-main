from .preprocessing import build_ticket_query

MAX_CONTEXT_DOCUMENTS = 5
MAX_DOCUMENT_CHARS = 500
MAX_TICKET_CHARS = 2000

MODULE_GUIDE = {
    "finance": (
        "Accounting, supplier bills, payments, "
        "vouchers, ledgers and financial periods."
    ),
    "inventory": (
        "Stock, warehouses, stock valuation, "
        "stock transfers and inventory counts."
    ),
    "sales": (
        "Customer invoices, sales orders, "
        "discounts, quotations and credit limits."
    ),
    "procurement": (
        "Purchase orders, suppliers, buyers, "
        "purchasing and approval workflows."
    ),
    "hr_payroll": (
        "Employees, payroll, salaries, attendance, "
        "payslips and payroll bank exports."
    ),
    "other": (
        "Unknown or unrelated business processes."
    ),
}


def build_rag_context(ticket, results, documents):

    document_map = {
        document["id"]: document
        for document in documents
    }

    sources = []
    seen = set()

    for result in results:

        if result.source_id in seen:
            continue

        document = document_map.get(
            result.source_id
        )

        if document is None:
            continue

        source = {
            "source_id": result.source_id,
            "source_type": result.source_type,
            "module": result.module,
        }

        # Only nontechnical historical symptoms
        # are included as contextual text.
        # Never include root causes or repair steps.
        if (
            result.source_type == "ticket"
            and not result.is_technical
        ):

            source["incident_description"] = (
                document.get("text", "")
                [:MAX_DOCUMENT_CHARS]
            )

        sources.append(source)

        seen.add(result.source_id)

        if len(sources) >= MAX_CONTEXT_DOCUMENTS:
            break

    return {
        "ticket_text": build_ticket_query(ticket)[
            :MAX_TICKET_CHARS
        ],
        "module_guide": MODULE_GUIDE,
        "retrieved_sources": sources,
    }
