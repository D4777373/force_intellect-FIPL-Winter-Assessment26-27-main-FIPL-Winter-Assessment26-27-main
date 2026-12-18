import json
import time

from solution.semantic_passages import (
    SemanticPassageRetriever,
)

from solution.llm_evidence_verifier import (
    LLMEvidenceVerifier,
)

from solution.answer_builder import (
    contains_restricted_content,
)


retriever = SemanticPassageRetriever()

verifier = LLMEvidenceVerifier(
    model="qwen2.5:3b",
    threads=8,
    timeout=120,
)

ticket = {
    "subject": "Supplier communication",
    "description": (
        "Purchase documents are being emailed "
        "to a supplier representative who "
        "no longer works there."
    ),
}

candidates = [
    p for p in retriever.search(ticket, top_k=3)
    if not contains_restricted_content(
        p["symptom"]
    )
    and not contains_restricted_content(
        p["guidance"]
    )
]

start = time.perf_counter()

selected, usage = verifier.verify(
    ticket,
    candidates,
)

print("Warm-up status:", verifier.last_status)

print(
    "Warm-up seconds:",
    round(time.perf_counter() - start, 4),
)

print("Token usage:", usage)

print(
    "Selected:",
    selected["symptom"]
    if selected else None,
)

print(
    "Verifier statistics:",
    json.dumps(dict(verifier.stats), indent=2),
)

assert verifier.last_status in {
    "selected",
    "abstained",
}, "Warm-up failed"

print("Hybrid warm-up completed.")
