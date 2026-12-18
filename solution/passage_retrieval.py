import math
import re

from collections import Counter

from .module_passages import load_module_passages
from .preprocessing import build_ticket_query


ALIASES = {
    "voided": "cancelled",
    "canceled": "cancelled",
    "cancellation": "cancelled",
    "vendor": "supplier",
    "vendors": "supplier",
    "suppliers": "supplier",
    "payments": "payment",
    "goods": "item",
    "items": "item",
    "products": "item",
    "product": "item",
    "expired": "expiry",
    "expiration": "expiry",
    "use-by": "expiry",
    "day": "date",
    "days": "date",
    "dates": "date",
    "payslip": "slip",
    "payslips": "slip",
    "slips": "slip",
    "excess": "extra",
    "surplus": "extra",
    "additional": "extra",
    "refused": "refuse",
    "refuses": "refuse",
    "reject": "refuse",
    "rejected": "refuse",
    "prices": "price",
    "rates": "rate",
    "lists": "list",
    "counts": "count",
    "stores": "store",
    "warehouse": "store",
    "blank": "empty",
    "orders": "order",
    "numbers": "number",
    "messages": "message",
    "layouts": "layout",
    "missing": "absent",
    "misses": "absent",
    "hides": "absent",
    "copies": "copy",
    "letters": "letter",
    "labels": "label",
    "published": "publish",
    "publishing": "publish",
    "received": "receive",
    "receiving": "receive",
    "approved": "approve",
    "approval": "approve",
    "approving": "approve",
    "printing": "print",
    "printed": "print",
    "searching": "search",
    "searches": "search",
    "sending": "send",
    "sent": "send",
    "returned": "return",
    "returning": "return",
}


STOP_WORDS = set("""
a an the is are was were be been being
to of for from in on at into with by
as and or but so if then than that this
these those it its we our us they their
them he she his her i my me you your
have has had do does did can could
would should will shall may might
please kindly help need want support
system erp issue problem something
anything really just still again
also very there here some any
how what when where why which
don doesn didn isn aren won wouldn
t s m re ve ll
""".split())


def normalize_terms(text):

    text = text.casefold()

    text = text.replace("’", "'")

    # Normalize equivalent descriptions of
    # display and printing symptoms.
    # These rules apply across all ERP modules.

    text = re.sub(
        r"\b(?:cuts?\s+off|cutting\s+off|"
        r"cut-off|truncat(?:e|es|ed|ing|ion)|"
        r"clipp(?:ed|ing)|clips?)\b",
        "truncated",
        text,
    )


    text = re.sub(
        r"\bsalary\s+slip\b",
        "payslip",
        text,
    )

    text = re.sub(
        r"\btime[\s-]+sheet\b",
        "timesheet",
        text,
    )

    text = re.sub(
        r"\buse[\s-]+by\b",
        "expiry",
        text,
    )

    words = re.findall(
        r"[a-z0-9]+(?:-[a-z0-9]+)*",
        text,
    )

    return {
        ALIASES.get(word, word)
        for word in words
        if word not in STOP_WORDS
    }


class PassageRetriever:

    def __init__(self, passages=None):

        self.passages = (
            load_module_passages()
            if passages is None
            else passages
        )

        self.documents = []

        frequencies = Counter()

        for passage in self.passages:

            symptom = normalize_terms(
                passage["symptom"]
            )

            guidance = normalize_terms(
                passage["guidance"]
            )

            terms = symptom | guidance

            frequencies.update(terms)

            self.documents.append({
                "passage": passage,
                "symptom_terms": symptom,
                "guidance_terms": guidance,
                "terms": terms,
            })

        n = len(self.documents)

        self.idf = {
            term: math.log(
                1 + (n - count + 0.5)
                / (count + 0.5)
            )
            for term, count in frequencies.items()
        }

    def weight(self, terms):

        return sum(
            self.idf.get(term, 1.0)
            for term in terms
        )

    def search(self, ticket, top_k=3):

        query = normalize_terms(
            build_ticket_query(ticket)
        )

        if not query:
            return []

        matches = []

        for document in self.documents:

            symptom = document["symptom_terms"]
            guidance = document["guidance_terms"]
            terms = document["terms"]

            common = query & terms
            symptom_common = query & symptom
            guidance_common = query & guidance

            if len(common) < 2:
                continue

            if not symptom_common:
                continue

            query_coverage = (
                self.weight(common)
                / max(self.weight(query), 1e-9)
            )

            symptom_coverage = (
                self.weight(symptom_common)
                / max(self.weight(symptom), 1e-9)
            )

            guidance_coverage = (
                self.weight(guidance_common)
                / max(self.weight(guidance), 1e-9)
            )

            score = (
                0.45 * symptom_coverage
                + 0.35 * query_coverage
                + 0.20 * guidance_coverage
            )

            matches.append({
                **document["passage"],

                "score": round(score, 4),

                "query_coverage": round(
                    query_coverage, 4
                ),

                "symptom_coverage": round(
                    symptom_coverage, 4
                ),

                "matched_terms": sorted(common),

                "symptom_matches": sorted(
                    symptom_common
                ),
            })

        matches.sort(
            key=lambda result: (
                -result["score"],
                result["passage_id"],
            )
        )

        return matches[:top_k]
