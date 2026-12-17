import re
import unicodedata


STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "of", "to", "in", "on",
    "at", "for", "from", "with", "by", "as",
    "and", "or", "it", "its", "this", "that",
    "these", "those", "i", "we", "you", "he",
    "she", "they", "my", "our", "your", "their",
    "me", "us", "them", "please", "pls",
    "kindly", "help", "hello", "hi", "thanks",
    "thank", "there", "here", "am"
})


TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:[-_][a-z0-9]+)*"
)


def normalize_text(text):
    """
    Normalize text without changing its meaning.
    """
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize(text):
    """
    Convert normalized text into meaningful tokens.

    Preserve error codes, configuration keys,
    numbers and negation words.
    """
    normalized = normalize_text(text)

    tokens = TOKEN_PATTERN.findall(normalized)

    return [
        token
        for token in tokens
        if token not in STOP_WORDS
    ]


def token_set(text):
    """
    Return unique tokens for similarity calculation.
    """
    return set(tokenize(text))


def build_ticket_query(ticket):
    """
    Combine searchable incoming ticket fields.

    Client-selected module and client identity
    are deliberately excluded.
    """
    fields = (
        "subject",
        "description",
        "attachments_text",
    )

    parts = []

    for field in fields:
        value = ticket.get(field)

        if isinstance(value, str) and value.strip():
            parts.append(value.strip())

    return "\n".join(parts)
