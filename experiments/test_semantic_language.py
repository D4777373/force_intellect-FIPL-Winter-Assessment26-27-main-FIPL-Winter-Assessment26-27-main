from solution.semantic_passages import (
    SemanticPassageRetriever,
)

from solution.passage_retrieval import (
    PassageRetriever,
)


semantic = SemanticPassageRetriever()

lexical = PassageRetriever()


cases = [

    "Half of my narration gets chopped "
    "when printing the expense voucher.",

    "The buying document still goes "
    "to our vendor's former representative.",

    "The employee identification card "
    "doesn't display their chosen name.",

    "A piece of reusable equipment was "
    "handed back but remains outstanding.",

    "The customer's printed bill does not "
    "show the markdown we offered.",

    "The price comparison is misleading "
    "because the packaging quantities differ.",

    "My salary statement from a previous "
    "calendar year is not showing.",

    "The experimental calibration device "
    "cannot synchronize its sensor.",
]


for text in cases:

    ticket = {
        "subject": "Support request",
        "description": text,
    }

    print("\n" + "=" * 70)
    print("TICKET:", text)

    print("\nLEXICAL RESULTS:")

    for p in lexical.search(ticket):

        print(
            p["passage_id"],
            p["score"],
            p["symptom"],
        )

    print("\nSEMANTIC RESULTS:")

    for p in semantic.search(ticket):

        print(
            p["passage_id"],
            p["semantic_score"],
            p["symptom"],
        )
