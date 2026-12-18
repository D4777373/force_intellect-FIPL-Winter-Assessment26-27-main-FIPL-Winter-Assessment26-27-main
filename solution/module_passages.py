import re

from .config import MODULES_DIR
from .preprocessing import tokenize


def load_module_passages():

    passages = []

    for path in sorted(MODULES_DIR.glob("*.txt")):

        module = path.stem.lower()

        source_id = "MOD-" + module.upper()

        text = path.read_text(
            encoding="utf-8"
        )

        # Handle notes containing several
        # bullet points on the same line.
        bullets = re.findall(
            r"(?:^|\n|(?<=[.!?]))\s*-\s+"
            r"(.+?)"
            r"(?=\n\s*-\s+|(?<=[.!?])\s*-\s+|\n\s*\n|$)",
            text,
            flags=re.DOTALL,
        )

        for number, bullet in enumerate(
            bullets, start=1
        ):

            content = " ".join(
                bullet.split()
            )

            if ":" not in content:
                continue

            symptom, guidance = content.split(
                ":", 1
            )

            symptom = symptom.strip()
            guidance = guidance.strip()

            if not symptom or not guidance:
                continue

            passages.append({
                "passage_id": (
                    f"{source_id}-P{number:03d}"
                ),
                "source_id": source_id,
                "module": module,
                "symptom": symptom,
                "guidance": guidance,
                "text": content,
                "tokens": sorted(
                    set(tokenize(content))
                ),
            })

    return passages
