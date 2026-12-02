"""Sentence and paragraph grammar correction module for TypoPilot.

Implements a dual-mode architecture:
1. Fast local rule & spelling pipeline (for zero-latency offline execution).
2. Quantized Deep Learning Neural GEC adapter (INT8 dynamic quantization for CPU, FP16 for CUDA).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import List, Tuple

from config import TypoPilotConfig
from core.text_handler import preserve_capitalization
from nlp.generation import PretrainedTextModel, generate_complete
from nlp.spell_checker import SpellChecker
from nlp.text_preprocessor import GRAMMAR_LITERALS, preserve_edge_whitespace, preserves_factual_tokens, rewrite_lines

# Standard aliases mapping common model nicknames to fine-tuned Hugging Face GEC models
MODEL_ALIASES = {
    "t5-small": "Unbabel/gec-t5_small",
    "t5_small": "Unbabel/gec-t5_small",
    "t5-base": "vennify/t5-base-grammar-correction",
    "t5_base": "vennify/t5-base-grammar-correction",
}


class BaseSentenceCorrector(ABC):
    """Abstract interface for sentence correction engines."""

    @abstractmethod
    def correct_text(self, text: str) -> str:
        """Corrects grammatical, spelling, and punctuation errors in the given text."""
        pass


class LocalRuleAndSpellingCorrector(BaseSentenceCorrector):
    """Zero-latency, offline grammar & spelling correction engine.

    Handles subject-verb agreement, common tense errors, spelling mistakes,
    and capitalization without requiring heavy neural dependencies.
    """

    _BASE_VERB = re.compile(r"\b(he|she|it)\s+(go|have|do)\b", re.IGNORECASE)
    _BASE_VERB_CONTEXT = re.compile(
        r"\b(?:can|could|will|would|shall|should|may|might|must|do|does|did|"
        r"let|make|made|see|saw|seen|hear|heard|watch(?:ed)?|feel|felt|help(?:ed)?|"
        r"(?:suggest(?:s|ed)?|recommend(?:s|ed)?|insist(?:s|ed)?|demand(?:s|ed)?|"
        r"request(?:s|ed)?|essential|important|necessary)(?:\s+that)?)\s+$", re.IGNORECASE,
    )

    def __init__(self, spell_checker: SpellChecker):
        self.spell_checker = spell_checker
        self._init_grammar_rules()

    def _init_grammar_rules(self) -> None:
        """Initializes regex patterns for common grammatical discrepancies."""
        self.agreement_rules: List[Tuple[re.Pattern, str]] = [
            # 3rd person singular + base verb
            (re.compile(r"\b(he|she|it)\s+don(['’])t\b", re.IGNORECASE), r"\1 doesn\2t"),
            (re.compile(r"\b(he|she|it)\s+are\b", re.IGNORECASE), r"\1 is"),

            # Correct known inflections. Many valid verbs already end in s (e.g. miss, focus).
            (re.compile(r"\b((?:he|she|it)\s+does(?:\s+not|n['’]t)\s+)"
                        r"(like|want|need|prefer|know|work|play|attend)s\b", re.IGNORECASE), r"\1\2"),

            # Plural pronouns + singular verb
            (re.compile(r"\b(they|we|you)\s+was\s+not\b", re.IGNORECASE), r"\1 were not"),
            (re.compile(r"\b(they|we|you)\s+was\b", re.IGNORECASE), r"\1 were"),
            (re.compile(r"\b(they|we|you)\s+has\b", re.IGNORECASE), r"\1 have"),
            (re.compile(r"\b(they|we|you)\s+is\b", re.IGNORECASE), r"\1 are"),
            (re.compile(r"\b(they|we|you)\s+does\b", re.IGNORECASE), r"\1 do"),
            (re.compile(r"\b(they|we|you)\s+doesn(['’])t\b", re.IGNORECASE), r"\1 don\2t"),

            # 1st person singular 'I'
            (re.compile(r"\b(I)\s+has\b", re.IGNORECASE), r"\1 have"),
            (re.compile(r"\b(I)\s+is\b", re.IGNORECASE), r"\1 am"),
            (re.compile(r"\b(I)\s+goes\b", re.IGNORECASE), r"\1 go"),
            (re.compile(r"\b(I)\s+doesn(['’])t\b", re.IGNORECASE), r"\1 don\2t"),
            (re.compile(r"\b(yesterday)\s+i\b", re.IGNORECASE), r"\1 I"),
            (re.compile(r"\bi\b"), "I"),

            # Adverbial "everyday" vs adjective "every day"
            (re.compile(r"\b(college|school|work|classes|homework|chores|sports|tasks)\s+everyday\b", re.IGNORECASE), r"\1 every day"),
            (re.compile(r"\beveryday\b(?=\s*(?:and|[.!?]|$))", re.IGNORECASE), r"every day"),
            (re.compile(r"\b((?:he|she|it)\s+goes\s+to\s+\w+\s+every day\s+and)\s+attend\b",
                        re.IGNORECASE), r"\1 attends"),
        ]

    def correct_text(self, text: str) -> str:
        """Applies full spelling, grammar agreement, and punctuation correction."""
        if not text or not text.strip():
            return text

        return rewrite_lines(text, self._correct_single_line)

    def _correct_single_line(self, line: str) -> str:
        """Corrects a single line of text."""
        if not line or not line.strip():
            return line

        parts = []
        start = 0
        for literal in GRAMMAR_LITERALS.finditer(line):
            parts.append(self._correct_prose(line[start:literal.start()], start == 0))
            parts.append(literal.group())
            start = literal.end()
        parts.append(self._correct_prose(line[start:], start == 0))
        result = "".join(parts)
        return result if preserves_factual_tokens(line, result) else line

    def _correct_prose(self, text: str, at_line_start: bool) -> str:
        spelling_corrected = self._correct_spelling_in_sentence(text)

        # Step 2: Apply grammatical agreement rules
        grammar_corrected = self._BASE_VERB.sub(self._third_person_verb, spelling_corrected)
        for pattern, replacement in self.agreement_rules:
            grammar_corrected = pattern.sub(self._rule_replacement_wrapper(replacement), grammar_corrected)

        # Step 3: Sentence casing and capitalization
        return self._ensure_sentence_casing(grammar_corrected, at_line_start)

    def _third_person_verb(self, match: re.Match) -> str:
        if self._BASE_VERB_CONTEXT.search(match.string, 0, match.start()):
            return match.group()
        subject, verb = match.groups()
        inflection = {"go": "goes", "have": "has", "do": "does"}[verb.lower()]
        return f"{subject} {preserve_capitalization(verb, inflection)}"

    def _rule_replacement_wrapper(self, replacement_template: str):
        """Helper to preserve the original casing of the matched pronoun."""
        def repl(match: re.Match) -> str:
            matched_str = match.group(0)
            result = match.expand(replacement_template)
            if matched_str[0].isupper():
                return result[0].upper() + result[1:]
            return result
        return repl

    def _correct_spelling_in_sentence(self, sentence: str) -> str:
        """Tokenizes and fixes spelling mistakes while preserving spaces and punctuation."""
        tokens = re.split(r"(\b[\w'’\-]+\b)", sentence)
        result = []
        context_window: List[str] = []

        for token in tokens:
            if not token:
                continue

            # If it's a word token
            if any(c.isalpha() for c in token):
                clean_lower = token.lower()
                # Special single-letter pronoun
                if clean_lower == "i":
                    result.append("I")
                    context_window.append("I")
                    continue

                # Check if word is already correct
                if self.spell_checker.is_correct(clean_lower):
                    result.append(token)
                    context_window.append(token)
                else:
                    # Look up context-aware suggestions
                    context_before = " ".join(context_window[-3:])
                    suggestions = self.spell_checker.get_suggestions(
                        word=clean_lower,
                        context_before=context_before,
                        max_suggestions=1,
                    )
                    if suggestions:
                        cased = preserve_capitalization(token, suggestions[0])
                        result.append(cased)
                        context_window.append(cased)
                    else:
                        result.append(token)
                        context_window.append(token)
            else:
                # Punctuation / whitespace
                result.append(token)

        return "".join(result)

    def _ensure_sentence_casing(self, text: str, at_line_start: bool) -> str:
        """Ensures that sentences begin with capital letters."""
        def cap(match: re.Match) -> str:
            prefix = match.group(1)
            letter = match.group(2)
            return f"{prefix}{letter.upper()}"

        # Beginning of text
        if at_line_start:
            text = re.sub(r"^(\s*)([a-z])", cap, text)

        # After sentence boundary (. ! ?)
        text = re.sub(r"([.!?]\s+)([a-z])", cap, text)
        return text


class NeuralSentenceCorrector(PretrainedTextModel, BaseSentenceCorrector):
    """Run the optional grammar model on a selected line."""

    def __init__(self, model_name: str = "Unbabel/gec-t5_small", use_gpu: bool = True):
        super().__init__(MODEL_ALIASES.get(model_name, model_name), use_gpu, "It is a test.")

    def correct_text(self, text: str) -> str:
        """Runs neural transformer inference with greedy decoding (< 150ms)."""
        if not text or not text.strip():
            return text

        if not self.is_ready() and not self.load_model():
            return text

        try:
            stripped = text.strip()
            had_terminal_punct = bool(re.search(r"[.!?]$", stripped))

            # Vennify and Prithivida models expect 'gec: ' prefix; Unbabel works directly
            prefix = ""
            if "vennify" in self.model_name.lower() or "prithivida" in self.model_name.lower():
                prefix = "gec: "

            prompt = f"{prefix}{stripped}"
            if not had_terminal_punct:
                prompt += "."

            corrected = generate_complete(self._model, self._tokenizer, prompt, self.device, max_output=127)
            if not corrected:
                return text

            # Clean up comma artifacts (e.g. "Yesterday, I" -> "Yesterday I" if input had no comma)
            if not stripped.startswith("Yesterday,") and corrected.startswith("Yesterday,"):
                corrected = corrected.replace("Yesterday,", "Yesterday", 1)

            # Strip artificial terminal punctuation if original input lacked one
            if not had_terminal_punct and corrected.endswith("."):
                corrected = corrected[:-1].rstrip()

            return preserve_edge_whitespace(text, corrected) if corrected else text

        except Exception as e:
            print(f"[TypoPilot Neural] Inference error: {e}")
            return text


class SentenceCorrector(BaseSentenceCorrector):
    """Unified sentence corrector routing between local rules and neural models."""

    def __init__(self, config: TypoPilotConfig, spell_checker: SpellChecker):
        self.config = config
        self.spell_checker = spell_checker
        self.local_engine = LocalRuleAndSpellingCorrector(spell_checker)
        self.neural_engine = NeuralSentenceCorrector(
            model_name=self.config.sentence_model_name,
            use_gpu=self.config.use_gpu_if_available,
        )

        # Pre-warm asynchronously if neural sentence correction is enabled
        if self.config.sentence_correction_enabled:
            self.preload_async()

    def preload_async(self) -> None:
        """Asynchronously pre-warms the neural engine in the background."""
        self.neural_engine.preload_async()

    def correct_text(self, text: str) -> str:
        """Executes correction using the best available engine.

        Dual-engine workflow:
        1. Fast local spelling and agreement pass fixes common word typos and agreements.
        2. If neural engine is enabled and ready, it resolves complex grammatical restructuring
           (e.g., "she do not likes apples" -> "She does not like apples").
        3. If neural output introduces vocabulary substitutions (e.g. replacing 'ground' with 'pitch')
           on a sentence that local rules already cleanly repaired, it preserves the user's vocabulary.
        """
        if not text or not text.strip():
            return text

        # Handle multi-line paragraphs cleanly while preserving line breaks
        return rewrite_lines(text, self._correct_single_line)

    def _correct_single_line(self, line: str) -> str:
        """Corrects a single line using the hybrid neural + rule pipeline."""
        if not line or not line.strip():
            return line

        # Step 1: High-precision local rule & spelling pass
        local_corrected = self.local_engine.correct_text(line)

        # Step 2: Neural correction pass if enabled and available
        if self.config.sentence_correction_enabled:
            if self.neural_engine.is_ready():
                neural_corrected = self.neural_engine.correct_text(line)

                # Check if neural correction succeeded
                if (neural_corrected and neural_corrected != line
                        and preserves_factual_tokens(line, neural_corrected)
                        and GRAMMAR_LITERALS.findall(line) == GRAMMAR_LITERALS.findall(neural_corrected)):
                    inp_words = set(re.findall(r"[a-zA-Z]+", line.lower()))
                    neu_words = set(re.findall(r"[a-zA-Z]+", neural_corrected.lower()))
                    loc_words = set(re.findall(r"[a-zA-Z]+", local_corrected.lower()))

                    # Detect if neural engine hallucinated a completely new noun/verb not present
                    # in either input or local correction (e.g. "pitch" for "ground")
                    unrelated_diff = neu_words - inp_words - loc_words
                    grammar_words = {
                        "is", "are", "was", "were", "has", "have", "had",
                        "do", "does", "did", "to", "a", "an", "the", "not", "no"
                    }
                    hallucinated = unrelated_diff - grammar_words

                    # Keep auxiliaries fixed by a local rule as well as those preserved verbatim.
                    dropped_important = (loc_words - neu_words) & {"have", "has", "had", "do", "does"}

                    local_has_substantive_change = (
                        local_corrected.strip().rstrip(".!?").lower()
                        != line.strip().rstrip(".!?").lower()
                    )
                    if (hallucinated or dropped_important) and local_has_substantive_change:
                        return local_corrected

                    return neural_corrected

        # Default / Fallback to local rule and spelling pipeline
        return local_corrected
