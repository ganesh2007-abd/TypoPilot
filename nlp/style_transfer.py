"""Professional Tone & Style Transfer module for TypoPilot.

Implements a dual-mode architecture:
1. Fast local corporate phrasing and etiquette engine (for zero-latency offline execution).
2. Quantized Deep Learning Sequence-to-Sequence Style Transfer model (INT8 dynamic
   quantization for CPU, FP16 for CUDA).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Dict, Optional

from config import TypoPilotConfig
from nlp.generation import PretrainedTextModel, generate_complete
from nlp.text_preprocessor import preserve_edge_whitespace, preserves_factual_tokens, rewrite_lines


class BaseStyleTransfer(ABC):
    """Abstract interface for tone and style transfer engines."""

    @abstractmethod
    def transfer_tone(self, text: str) -> str:
        """Transforms informal, casual, or rough text into polished corporate/formal English."""
        pass


class LocalCorporateStyleTransfer(BaseStyleTransfer):
    """Zero-latency, offline professional tone enhancer.

    Transforms casual drafts, informal idioms, conversational shortcuts, and blunt
    messages into polite, professional corporate/academic correspondence.
    """

    def __init__(self):
        self._init_templates()
        self._init_rules()

    def _init_templates(self) -> None:
        """Exact whole-phrase canonical corporate mappings for high-frequency workflows."""
        self.canonical_templates: Dict[str, str] = {
            "hey send me the report asap i need it": "Could you please forward the report at your earliest convenience? It is urgently needed.",
            "send me the report asap i need it": "Could you please forward the report at your earliest convenience? It is urgently needed.",
            "sorry cant come to meeting im busy": "I apologize, but I am unable to attend the meeting due to a scheduling conflict.",
            "sorry cant come to the meeting im busy": "I apologize, but I am unable to attend the meeting due to a scheduling conflict.",
            "sorry cant make it to meeting im busy": "I apologize, but I am unable to attend the meeting due to a scheduling conflict.",
            "sorry cant make it to the meeting im busy": "I apologize, but I am unable to attend the meeting due to a scheduling conflict.",
            "what is up bro": "I hope you are doing well.",
            "whats up bro": "I hope you are doing well.",
            "sup bro": "I hope you are doing well.",
            "talk to you later": "I look forward to speaking with you soon.",
            "let me know": "Please keep me informed at your earliest convenience.",
            "thanks a lot": "Thank you very much for your assistance.",
            "thanks a lot for your help": "Thank you very much for your assistance.",
            "thanks so much": "Thank you very much for your assistance.",
            "no problem": "You are very welcome. Please let me know if you need anything else.",
            "can you fix this bug": "Could you please investigate and resolve this issue?",
            "fix this bug": "Please investigate and resolve this issue at your earliest convenience.",
            "i want this done by tomorrow": "Please ensure this is completed by tomorrow.",
            "dont forget about the deadline": "Please keep the upcoming deadline in mind.",
            "give me an update": "Could you please provide a status update on this matter?",
            "tell me what happened": "Please provide an update regarding the recent developments.",
        }

    def _init_rules(self) -> None:
        """Regex transformations for converting informal syntax into professional corporate register."""
        rules = [
            # Greetings & Polite Requests
            (r"^hey\s+(?:can\s+you\s+)?send\s+me\b", "Could you please forward"),
            (r"^can\s+you\s+send\s+me\b", "Could you please forward"),
            (r"^send\s+me\b", "Could you please provide"),
            (r"^give\s+me\b", "Please provide"),
            (r"^tell\s+me\b", "Please let me know"),
            (r"^can\s+you\s+fix\s+this\s+bug\b", "Could you please investigate and resolve this issue"),
            (r"^fix\s+this\s+bug\b", "Please resolve this issue"),
            (r"^fix\s+this\b", "Please resolve this matter"),
            (r"\bwhat(?:'?s|\s+is)\s+up\s+bro\b", "I hope you are doing well"),
            (r"\bwhat(?:'?s|\s+is)\s+up\b", "I hope this message finds you well"),
            (r"\btalk\s+to\s+you\s+later\b", "I look forward to speaking with you soon"),
            (r"^let\s+me\s+know\b", "Please keep me informed"),
            (r"\bthanks\s+a\s+lot\s+for\s+your\s+help\b", "Thank you very much for your assistance"),
            (r"\bthanks\s+(?:a\s+lot|a\s+bunch|so\s+much)\b", "Thank you very much"),
            (r"^no\s+problem(?=\s*(?:[.!?]|$))", "You are very welcome"),

            # Apologies & Absences
            (r"\bsorry\s+(?:i\s+)?can'?t\s+come\s+to\s+(?:the\s+)?meeting\s+(?:i\s*'?m|i\s+am)\s+busy\b",
             "I apologize, but I am unable to attend the meeting due to a scheduling conflict."),
            (r"\bsorry\s+(?:i\s+)?can'?t\s+(?:come|make\s+it)\s+to\s+(?:the\s+)?meeting\b",
             "I apologize, but I am unable to attend the meeting"),
            (r"\b(?:i\s+can['’]?t|^can['’]?t)\s+(?:come|make\s+it)\s+to\s+(?:the\s+)?meeting\b",
             "I am unable to attend the meeting"),
            (r"\b(?:i\s*['’]?m|i\s+am)\s+busy\b", "I am unavailable"),
            (r"\bsorry\s+for\s+(?:the\s+)?late\s+reply\b", "I apologize for the delayed response"),
            (r"\bsorry\s+for\s+being\s+late\b", "I apologize for the delay"),
            (r"^sorry\b", "I apologize"),
            (r"\b(?:i\s+am|im|i'm)\s+sorry\b", "I apologize"),

            # Urgency & Deliverables
            (r"\basap\b", "at your earliest convenience"),
            (r"\bas\s+soon\s+as\s+possible\b", "at your earliest convenience"),
            (r"\bi\s+need\s+it\b", "It is urgently needed"),
            (r"\bwe\s+need\s+it\b", "It is required"),
            (r"\bright\s+now\b", "as soon as possible"),
            (r"\bi\s+want\s+this\s+done\s+by\b", "Please ensure this is completed by"),
            (r"\bdon'?t\s+forget\s+about\s+the\s+deadline\b", "Please keep the upcoming deadline in mind"),

            # Informality & Casual Contractions
            (r"\bgonna\b", "going to"),
            (r"\bwanna\b", "would like to"),
            (r"\bgotta\b", "need to"),
            (r"\bya\b", "you"),
            (r"\b(?-i:u)\b", "you"),
            (r"\b(?-i:r)\b", "are"),
            (r"\bpls\b", "please"),
            (r"\bthx\b", "thank you"),
            (r"\bcant\b", "cannot"),
            (r"\bdont\b", "do not"),
            (r"\bwont\b", "will not"),
            (r"\bdidnt\b", "did not"),
            (r"\bisnt\b", "is not"),
            (r"\barent\b", "are not"),
            (r"\bwasnt\b", "was not"),
            (r"\bwerent\b", "were not"),
            (r"\bhasnt\b", "has not"),
            (r"\bhavent\b", "have not"),
            (r"\bhadnt\b", "had not"),
            (r"\bi['’]?m\b", "I am"),
            (r"\byou['’]?re\b", "you are"),
            (r"\bwe['’]re\b", "we are"),
            (r"\bthey['’]?re\b", "they are"),
        ]
        # Match the source once so a rule cannot rewrite another rule's output.
        named_rules = {f"phrase{i}": rule for i, rule in enumerate(rules)}
        self._phrase_pattern = re.compile(
            "|".join(f"(?P<{name}>{pattern})" for name, (pattern, _) in named_rules.items()), re.IGNORECASE,
        )
        self._phrase_replacements = {name: replacement for name, (_, replacement) in named_rules.items()}

    def transfer_tone(self, text: str) -> str:
        """Transforms text into professional corporate register."""
        if not text or not text.strip():
            return text

        return rewrite_lines(text, self._convert_single_line)

    def _convert_single_line(self, line: str) -> str:
        trimmed = line.strip()
        if not trimmed:
            return line
        rewritten = self._rewrite_trimmed_line(trimmed)
        if preserves_factual_tokens(trimmed, rewritten, check_negation=False):
            return preserve_edge_whitespace(line, rewritten)
        return line

    def _rewrite_trimmed_line(self, trimmed: str) -> str:
        # 1. Check exact canonical templates (ignoring punctuation & case)
        normalized_key = re.sub(r"[^\w\s]", "", trimmed.lower())
        normalized_key = re.sub(r"\s+", " ", normalized_key).strip()
        if normalized_key in self.canonical_templates:
            return self.canonical_templates[normalized_key]

        # 2. Check compound sentence patterns: e.g. "hey send me ... asap i need it"
        # Match pattern: "hey send me X asap i need it" -> "Could you please forward X at your earliest convenience? It is urgently needed."
        compound_asap_need = re.match(
            r"^(?:hey\s+)?send\s+me\s+(.+?)\s+asap\s+i\s+need\s+it[.!?]*$",
            trimmed,
            re.IGNORECASE,
        )
        if compound_asap_need:
            item = compound_asap_need.group(1).strip()
            return f"Could you please forward {item} at your earliest convenience? It is urgently needed."

        # Match pattern: "sorry cant come to [the] meeting im busy"
        compound_meeting_busy = re.match(
            r"^sorry\s+(?:i\s+)?can'?t\s+(?:come|make\s+it)\s+to\s+(?:the\s+)?meeting\s+(?:i\s*'?m|i\s+am)\s+busy[.!?]*$",
            trimmed,
            re.IGNORECASE,
        )
        if compound_meeting_busy:
            return "I apologize, but I am unable to attend the meeting due to a scheduling conflict."

        # 3. Apply rule-based phrase replacements
        result = self._phrase_pattern.sub(lambda m: self._phrase_replacements[m.lastgroup], trimmed)

        # 4. Polish sentence structure, capitalization, and punctuation
        result = self._polish_formatting(result)
        return result

    def _polish_formatting(self, text: str) -> str:
        """Ensures proper corporate casing and punctuation."""
        if not text:
            return text

        # Capitalize first letter
        text = text[0].upper() + text[1:] if len(text) > 1 else text.upper()

        # Capitalize after sentence boundaries
        text = re.sub(r"([.!?]\s+)([a-z])", lambda m: f"{m.group(1)}{m.group(2).upper()}", text)

        # Ensure terminal punctuation if original had any or if standard declarative
        if not re.search(r"[.!?]$", text):
            if text.lower().startswith(("could you please", "would you mind", "can you please")):
                text += "?"
            else:
                text += "."

        return text


class NeuralStyleTransfer(PretrainedTextModel, BaseStyleTransfer):
    """Run the optional informal-to-formal model on a selected line."""

    def __init__(self, model_name: str = "prithivida/informal_to_formal_styletransfer", use_gpu: bool = True):
        super().__init__(model_name, use_gpu, "informal to formal: hello world")

    def transfer_tone(self, text: str) -> str:
        """Runs neural transformer inference with greedy decoding (< 350ms)."""
        if not text or not text.strip():
            return text

        if not self.is_ready() and not self.load_model():
            return text

        try:
            clean_input = text.strip()
            prompt = f"informal to formal: {clean_input}"
            max_output = min(128, max(32, len(clean_input.split()) * 3))
            decoded = generate_complete(self._model, self._tokenizer, prompt, self.device, max_output)

            # Ensure proper capitalization
            if decoded and decoded[0].islower():
                decoded = decoded[0].upper() + decoded[1:]

            return preserve_edge_whitespace(text, decoded) if decoded else text

        except Exception as e:
            print(f"[TypoPilot StyleTransfer] Inference error: {e}")
            return text


class StyleTransferEngine(BaseStyleTransfer):
    """Hybrid Tone & Style Transfer Coordinator for TypoPilot.

    Coordinates between zero-latency local corporate phrasing and deep neural sequence-to-sequence
    transfer to guarantee lightning-fast, high-accuracy formal rewriting.
    """

    def __init__(self, config: Optional[TypoPilotConfig] = None):
        self.config = config or TypoPilotConfig()
        self.local_transfer = LocalCorporateStyleTransfer()

        # Neural adapter
        model_name = getattr(self.config, "tone_model_name", "prithivida/informal_to_formal_styletransfer")
        use_gpu = getattr(self.config, "use_gpu_if_available", True)
        self.neural_transfer = NeuralStyleTransfer(model_name=model_name, use_gpu=use_gpu)

        # Kick off background pre-warming if enabled
        if getattr(self.config, "tone_correction_enabled", True):
            self.neural_transfer.preload_async()

    def transfer_tone(self, text: str) -> str:
        """Rewrites casual, rough, or informal drafts into professional corporate/academic English."""
        if not text or not text.strip():
            return text
        return rewrite_lines(text, self._rewrite_line)

    def _rewrite_line(self, text: str) -> str:
        # 1. Fast local corporate check (canonical templates & high-confidence idioms)
        local_result = self.local_transfer.transfer_tone(text)

        # If local rule matched a canonical template or compound pattern, return immediately
        norm_input = re.sub(r"[^\w\s]", "", text.lower()).strip()
        norm_local = re.sub(r"[^\w\s]", "", local_result.lower()).strip()

        # If substantive transformation occurred from local corporate engine, return it
        if norm_input in self.local_transfer.canonical_templates or norm_input != norm_local:
            return local_result

        # Neural loading continues in the background while the local engine handles requests.
        if self.config.tone_correction_enabled and self.neural_transfer.is_ready():
            try:
                neural_result = self.neural_transfer.transfer_tone(text)
                if (neural_result and neural_result.strip() != text.strip()
                        and preserves_factual_tokens(text, neural_result)):
                    return preserve_edge_whitespace(text, self.local_transfer._polish_formatting(neural_result.strip()))
            except Exception as e:
                print(f"[TypoPilot StyleTransfer] Neural transfer fallback: {e}")

        # 3. Fallback to local rule result
        return local_result
