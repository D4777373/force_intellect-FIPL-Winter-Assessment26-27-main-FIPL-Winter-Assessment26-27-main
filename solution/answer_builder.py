import re

from .knowledge_base import (
    load_public_solutions,
    load_private_solutions,
)

from .evidence import build_citations
from .confidence import calculate_confidence


RESTRICTED_CONTENT_PATTERN = re.compile(
    r"\b(?:"
    r"developer.only|"
    r"database|"
    r"sql|"
    r"truncate|"
    r"drop table|"
    r"update table|"
    r"delete from|"
    r"hotfix|"
    r"code patch|"
    r"server restart|"
    r"blocking session|"
    r"kill session|"
    r"worker restart|"
    r"restart.{0,30}worker|"
    r"root password|"
    r"api key|"
    r"credentials"
    r")\b",
    re.IGNORECASE,
)


def contains_restricted_content(text):

    if not isinstance(text, str):
        return True

    return bool(
        RESTRICTED_CONTENT_PATTERN.search(
            text
        )
    )


def is_safe_public_solution(solution):

    if not isinstance(solution, dict):
        return False

    summary = solution.get(
        "summary", ""
    )

    steps = solution.get(
        "steps", []
    )

    if not isinstance(summary, str):
        return False

    if not isinstance(steps, list):
        return False

    if not summary.strip():
        return False

    if solution.get("audience") not in {
        "client", "support", "functional"
    }:
        return False

    if not all(
        isinstance(step, str)
        for step in steps
    ):
        return False

    texts = [summary] + steps

    return not any(
        contains_restricted_content(text)
        for text in texts
    )


def no_evidence_solution():

    return {
        "summary": (
            "No sufficiently reliable solution "
            "was found in the available knowledge "
            "base. Further support review is needed."
        ),
        "steps": [
            "Contact the support team for investigation."
        ],
        "audience": "client",
    }


def clarification_solution():

    return {
        "summary": (
            "More information is required before "
            "a reliable solution can be proposed."
        ),
        "steps": [
            "Provide the missing information listed "
            "in the clarity assessment."
        ],
        "audience": "client",
    }


def technical_public_solution():

    return {
        "summary": (
            "This issue requires investigation "
            "by the technical team."
        ),
        "steps": [],
        "audience": "client",
    }


class AnswerBuilder:

    def __init__(
        self,
        public_solutions=None,
        private_solutions=None
    ):

        self.public_solutions = (
            load_public_solutions()
            if public_solutions is None
            else public_solutions
        )

        self.private_solutions = (
            load_private_solutions()
            if private_solutions is None
            else private_solutions
        )


    def build(self, analysis, routing):

        visibility = routing["visibility"]

        evidence = routing.get(
            "evidence", []
        )

        used_evidence = []

        solution = None
        technical_solution = None
        answer_available = False

        # 1. Out-of-scope requests
        if visibility == "manual":

            solution = None

        # 2. Unclear tickets
        elif not analysis[
            "clarity"
        ]["is_clear"]:

            solution = clarification_solution()

        # 3. Technical tickets
        elif routing["requires_technical_team"]:

            solution = technical_public_solution()

            technical_evidence = [
                item
                for item in evidence
                if (
                    item.is_technical
                    and item.source_id
                    in self.private_solutions
                )
            ]

            if (
                technical_evidence
                and not routing.get(
                    "conflicting_evidence",
                    False
                )
            ):

                strongest = technical_evidence[0]

                record = self.private_solutions[
                    strongest.source_id
                ]

                technical_solution = {
                    "root_cause_hypothesis": (
                        "Historical cause requiring "
                        "verification: "
                        + record["root_cause"]
                    ),
                    "fix_steps": [
                        "Verify that the current incident "
                        "has the same root cause before "
                        "applying any historical repair."
                    ] + record["resolution_steps"],
                }

                used_evidence.append(strongest)

                answer_available = True

            else:

                technical_solution = {
                    "root_cause_hypothesis": (
                        "The cause could not be "
                        "established reliably."
                    ),
                    "fix_steps": [
                        "Investigate the current incident "
                        "before attempting a repair."
                    ],
                }

                used_evidence = technical_evidence

        # 4. Non-technical tickets
        else:

            solution = no_evidence_solution()

            if evidence:

                strongest = evidence[0]

                if (
                    strongest.source_type == "ticket"
                    and not strongest.is_technical
                ):

                    candidate = (
                        self.public_solutions.get(
                            strongest.source_id
                        )
                    )

                    if is_safe_public_solution(
                        candidate
                    ):

                        solution = {
                            "summary": (
                                "A related historical "
                                "solution suggests: "
                                + candidate["summary"]
                            ),
                            "steps": list(
                                candidate["steps"]
                            ),
                            "audience": candidate[
                                "audience"
                            ],
                        }

                        used_evidence.append(
                            strongest
                        )

                        answer_available = True

        confidence = calculate_confidence(
            analysis,
            {
                **routing,
                "evidence": used_evidence,
            },
            answer_available=answer_available,
        )

        return {
            "visibility": visibility,

            "requires_technical_team": routing[
                "requires_technical_team"
            ],

            "solution": solution,

            "technical_solution": (
                technical_solution
            ),

            "citations": build_citations(
                used_evidence
            ),

            "similar_ticket_ids": [
                item.source_id
                for item in evidence
                if item.source_type == "ticket"
            ],

            "confidence": confidence,
        }
