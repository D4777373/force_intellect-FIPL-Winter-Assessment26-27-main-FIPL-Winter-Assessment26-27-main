import re

from .preprocessing import (
    normalize_text,
    build_ticket_query,
)


MODULE_KEYWORDS = {
    "finance": {
        "finance", "accounting", "ledger",
        "supplier bill", "vendor bill",
        "supplier invoice", "vendor invoice",
        "payment", "petty cash", "voucher",
        "cash book", "bank reconciliation",
        "accounting period", "closed month",
        "expense claim", "journal entry",
    },

    "inventory": {
        "inventory", "stock", "warehouse",
        "stock valuation", "stock value",
        "stock count", "item stock",
        "stores", "stock transfer",
        "serial number", "batch number",
        "shelf label", "tool loan",
        "free stock", "stock adjustment",
    },

    "sales": {
        "sales", "sales order", "customer",
        "customer invoice", "customer bill",
        "discount", "credit limit",
        "price list", "quotation",
        "salesperson", "delivery note",
        "packing message", "e-invoice",
    },

    "procurement": {
        "procurement", "purchase order",
        "purchase requisition", "buyer",
        "buying", "goods receipt",
        "supplier quotation",
        "quote request", "quote comparison",
        "purchasing", "supplier contact",
        "order approval", "supplier message",
    },

    "hr_payroll": {
        "hr", "payroll", "payslip",
        "salary", "employee", "attendance",
        "leave", "joining date", "pay plan",
        "emergency contact", "staff badge",
        "pay date", "bank file",
    },
}


ERROR_CODE_MODULES = {
    "fin": "finance",
    "inv": "inventory",
    "sal": "sales",
    "prc": "procurement",
    "hr": "hr_payroll",
}


def contains_phrase(text, phrase):

    pattern = (
        r"(?<!\w)"
        + re.escape(phrase)
        + r"(?!\w)"
    )

    return bool(re.search(pattern, text))


def module_scores(ticket, results=()):

    text = normalize_text(
        build_ticket_query(ticket)
    )

    scores = {
        module: 0.0
        for module in MODULE_KEYWORDS
    }

    # 1. Domain-specific terminology
    for module, keywords in MODULE_KEYWORDS.items():

        for keyword in keywords:

            if contains_phrase(text, keyword):

                weight = (
                    2.0
                    if " " in keyword
                    else 1.0
                )

                scores[module] += weight

    # 2. ERP error-code prefixes
    for prefix, module in ERROR_CODE_MODULES.items():

        pattern = rf"\b{prefix}-[a-z0-9-]+"

        if re.search(pattern, text):

            scores[module] += 5.0

    # 3. Identify modules supported directly
    # by the incoming ticket.
    direct_evidence_modules = {
        module
        for module, score in scores.items()
        if score > 0
    }

    # 4. Retrieval can reinforce existing evidence,
    # but cannot force an unsupported module.
    for result in list(results)[:3]:

        if (
            result.module in direct_evidence_modules
            and result.score >= 0.15
        ):

            scores[result.module] += (
                result.score * 2.0
            )

    return scores


def classify_module(ticket, results=()):

    scores = module_scores(
        ticket,
        results
    )

    ranked = sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            item[0],
        )
    )

    best_module, best_score = ranked[0]
    second_score = ranked[1][1]

    # No supporting evidence.
    if best_score == 0:

        return {
            "module": "other"
        }

    # Ambiguous classification.
    if best_score == second_score:

        return {
            "module": "other"
        }

    return {
        "module": best_module
    }
