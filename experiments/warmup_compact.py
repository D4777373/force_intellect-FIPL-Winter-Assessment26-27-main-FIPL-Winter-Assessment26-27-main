import json
import sys
import time

from solution.compact_agent import CompactAgent


model = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "qwen2.5:1.5b"
)

agent = CompactAgent(
    model=model,
    threads=8,
    timeout=120,
)

start = time.perf_counter()

decision, usage = agent.analyze({
    "ticket_text": (
        "The warehouse stock count "
        "does not match the physical count."
    ),
})

if decision is None:

    raise RuntimeError(
        "Model warm-up failed."
    )

print("Model:", model)

print("Warm-up result:")

print(json.dumps(
    decision,
    indent=2,
))

print("Usage:", usage)

print(
    "Warm-up seconds:",
    round(
        time.perf_counter() - start,
        4,
    ),
)

print("Model warm-up: PASSED")
