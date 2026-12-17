from .classifier import classify_module
from .solvability import assess_solvability
from .clarity import assess_clarity


def analyze_ticket(ticket, retrieval_results=()):

    solvability = assess_solvability(
        ticket
    )

    classification = classify_module(
        ticket,
        retrieval_results
    )

    clarity = assess_clarity(
        ticket,
        module=classification["module"],
        solvable=solvability["value"],
    )

    return {
        "solvable_by_ai": solvability,
        "classification": classification,
        "clarity": clarity,
    }
