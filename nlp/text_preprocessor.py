"""Text preprocessing and tokenization utilities for TypoPilot NLP engines."""

from __future__ import annotations

import re
from typing import Callable, List

_CONTACT = r"https?://[^\s<>]+|(?<![\w.+-])[\w.+-]+@[\w.-]+\.[a-z]{2,}"
_IDENTIFIER = r"(?<![\w-])(?=[\w-]*[^\W\d_])(?=[\w-]*\d)\w+(?:-\w+)*\b"
_AMOUNT = r"(?<!\w)[+-]?(?:[$€£₹¥]\s*)?[+-]?\d+(?:[.,:/-]\d+)*(?:%)?"
_FACTUAL_TOKENS = re.compile(
    rf"{_CONTACT}|{_IDENTIFIER}|{_AMOUNT}|"
    r"(?P<negation>\b(?:no|not|cannot|never|without|unable|neither|nor|nothing|nobody)\b|n['’]t\b)",
    re.IGNORECASE,
)

# Dotted abbreviations include their periods, so U.S. cannot become a sentence boundary.
GRAMMAR_LITERALS = re.compile(
    rf"(?i:{_CONTACT})|{_IDENTIFIER}|\b(?:[A-Z]\.){{2,}}|\b[A-Z]{{2,}}\b|"
    r"\b\w*_\w*\b|\b[A-Za-z]*[a-z][A-Z]\w*\b"
)


def preserve_edge_whitespace(source: str, replacement: str) -> str:
    if not source.strip():
        return source
    return source[:len(source) - len(source.lstrip())] + replacement + source[len(source.rstrip()):]


def rewrite_lines(text: str, rewrite: Callable[[str], str], should_continue: Callable[[], bool] | None = None) -> str:
    parts = re.split(r"(\r\n|\r|\n)", text)
    for index in range(0, len(parts), 2):
        if should_continue is not None and not should_continue():
            return text
        if parts[index].strip():
            parts[index] = rewrite(parts[index])
    return "".join(parts)


def preserves_factual_tokens(source: str, replacement: str, *, check_negation: bool = True) -> bool:
    def tokens(text):
        result = []
        for match in _FACTUAL_TOKENS.finditer(text):
            token = match.group()
            if match.lastgroup == "negation":
                if check_negation:
                    normalized = token.lower()
                    result.append("not" if normalized in ("cannot", "n't", "n’t", "unable") else normalized)
            else:
                result.append(token.rstrip(".,;!?"))
        return result

    return tokens(source) == tokens(replacement)


def clean_and_normalize(text: str) -> str:
    """Normalizes whitespace and standardizes unicode apostrophes/quotes."""
    if not text:
        return ""
    # Standardize curly quotes and apostrophes to standard ASCII
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return text.strip()


def extract_words(text: str) -> List[str]:
    """Tokenizes text into individual words while preserving contractions (e.g. don't)."""
    clean = clean_and_normalize(text)
    # Match words and internal apostrophes/hyphens
    return re.findall(r"\b[\w'-]+\b", clean, re.UNICODE)


def get_preceding_word(context: str) -> str:
    """Extracts the immediate word prior to the target word from context string."""
    words = extract_words(context)
    return words[-1].lower() if words else ""
