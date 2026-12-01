"""Read and replace text in the currently focused Windows control."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from uuid import uuid4

import uiautomation as auto
from pynput.keyboard import Controller, Key

from core import clipboard

_START = auto.TextPatternRangeEndpoint.Start
_END = auto.TextPatternRangeEndpoint.End
_CHAR = auto.TextUnit.Character
_WORD = r"\w+(?:['’\-]\w+)*"
Focus = tuple[int, tuple[int, ...]]


@dataclass
class TextTarget:
    """A snapshot for one operation. UI Automation ranges stay on its worker thread."""

    focus: Focus
    text: str
    selection: auto.TextRange | None = None
    span: auto.TextRange | None = None
    start: int | None = None


@dataclass(frozen=True)
class EditLocation:
    """The exact start of a replacement in a specific control."""

    focus: Focus
    start: int


@dataclass
class DetectedWord:
    target: TextTarget
    raw_word: str
    context_before: str = ""


def split_word_and_punctuation(token: str) -> tuple[str, str, str]:
    """Split a token such as '"recieved",' into a word and its surrounding marks."""
    match = re.fullmatch(rf"([^\w\s]*?)({_WORD})([^\w\s]*?)", token)
    if match:
        return match.group(1), match.group(2), match.group(3)
    return "", token.strip(), ""


def _comparable(text: str) -> str:
    return text.replace("\r\n", "\n")


class TextHandler:
    def __init__(self):
        self.keyboard_controller = Controller()

    def _focused_control(self):
        """Reject password fields before inspecting text or sending keys."""
        try:
            element = auto.GetFocusedControl()
            if element and not element.IsPassword:
                name = element.ClassName.lower()
                if "password" not in name and "secure" not in name:
                    hwnd = auto.GetForegroundWindow()
                    runtime_id = tuple(element.GetRuntimeId())
                    if hwnd and runtime_id:
                        return (hwnd, runtime_id), element
        except Exception:
            pass
        return None, None

    def _get_selection(self, element):
        """Return a single native range, or None when the provider has no selection."""
        pattern = element.GetPattern(auto.PatternId.TextPattern)
        ranges = pattern.GetSelection() if pattern is not None else None
        if ranges and len(ranges) != 1:
            raise ValueError("Multiple selections cannot be edited as a single range")
        return ranges[0] if ranges else None

    @staticmethod
    def _can_use_fallback(element) -> bool:
        # Ctrl+C in a non-editor can change state (for example, interrupt a terminal command).
        if element.ControlType != auto.ControlType.EditControl:
            return False
        value = element.GetPattern(auto.PatternId.ValuePattern)
        return value is None or not value.IsReadOnly

    @staticmethod
    def _start_offset(span):
        """Count provider text units from the start of the document."""
        prefix = span.Clone()
        prefix.MoveEndpointByRange(_END, span, _START, waitTime=0)
        return -prefix.MoveEndpointByUnit(_START, _CHAR, -2147483647, waitTime=0)

    @staticmethod
    def _end_caret(span):
        caret = span.Clone()
        caret.MoveEndpointByRange(_START, span, _END, waitTime=0)
        return caret

    def _target_is_current(self, target: TextTarget) -> bool:
        focus, element = self._focused_control()
        if focus != target.focus:
            return False
        if target.selection is None:
            return True
        current = self._get_selection(element)
        return (
            current is not None
            and current.Compare(target.selection)
            and target.span.GetText(-1) == target.text
            and self._start_offset(target.span) == target.start
        )

    def detect_word_at_cursor(self) -> DetectedWord | None:
        try:
            focus, element = self._focused_control()
            if focus is None:
                return None
            selection = self._get_selection(element)
            if selection is not None:
                return self._detect_uia_word(focus, selection)
            if self._can_use_fallback(element):
                return self._detect_fallback_word(focus)
            return None
        except Exception:
            return None

    def _detect_uia_word(self, focus, selection) -> DetectedWord | None:
        if not selection.Compare(self._end_caret(selection)):
            return None
        before, after = selection.Clone(), selection.Clone()
        before_count = -before.MoveEndpointByUnit(_START, _CHAR, -80, waitTime=0)
        after_count = after.MoveEndpointByUnit(_END, _CHAR, 80, waitTime=0)
        left, right = before.GetText(-1), after.GetText(-1)
        nearby = left + right
        caret = len(left)
        last_word = None
        for word in re.finditer(_WORD, nearby):
            if word.start() > caret:
                break
            last_word = word
        if last_word is None or (last_word.start() == 0 and before_count == 80):
            return None
        word_start, word_end = last_word.span()
        if word_end == len(nearby) and after_count == 80:
            return None
        if not re.fullmatch(r"[^\w\s]*[^\S\r\n]*", nearby[word_end:caret]):
            return None
        word = last_word.group()
        if not any(char.isalpha() for char in word):
            return None

        end = max(caret, word_end)
        span = selection.Clone()
        span.MoveEndpointByUnit(_START, _CHAR, word_start - caret, waitTime=0)
        span.MoveEndpointByUnit(_END, _CHAR, end - caret, waitTime=0)
        exact = nearby[word_start:end]
        if span.GetText(-1) != exact:
            return None

        return DetectedWord(
            TextTarget(focus, exact, selection, span, self._start_offset(span)),
            word,
            context_before=left[:word_start].strip(),
        )

    def _detect_fallback_word(self, focus) -> DetectedWord | None:
        with self.keyboard_controller.pressed(Key.ctrl, Key.shift):
            self.keyboard_controller.tap(Key.left)
        time.sleep(0.025)
        text = self._copy_selection(focus)
        if text:
            stripped = text.strip()
            _, word, _ = split_word_and_punctuation(stripped)
            if re.fullmatch(_WORD, word) and any(char.isalpha() for char in word):
                return DetectedWord(TextTarget(focus, text), word)
        self.release_fallback_selection(focus)
        return None

    def release_fallback_selection(self, focus: Focus) -> None:
        if self._focused_control()[0] == focus:
            self.keyboard_controller.tap(Key.right)

    def get_selected_text(self) -> TextTarget | None:
        try:
            focus, element = self._focused_control()
            if focus is None:
                return None
            selection = self._get_selection(element)
            if selection is not None:
                text = selection.GetText(-1)
                if text.strip():
                    return TextTarget(focus, text, selection, selection, self._start_offset(selection))
                return None
            if self._can_use_fallback(element):
                text = self._copy_selection(focus)
                if text and text.strip():
                    return TextTarget(focus, text)
        except Exception:
            pass
        return None

    def _copy_selection(self, focus: Focus) -> str | None:
        sentinel = uuid4().hex
        try:
            with clipboard.temporary_text(sentinel) as owned:
                if self._focused_control()[0] != focus:
                    return None
                with self.keyboard_controller.pressed(Key.ctrl):
                    self.keyboard_controller.tap("c")
                time.sleep(0.06)
                # A copy that didn't happen leaves the sentinel in place.
                copied, sequence = clipboard.read_text(focus[0])
                if sequence is not None and sequence != owned[0]:
                    owned[0] = sequence
                    if copied != sentinel and self._focused_control()[0] == focus:
                        return copied
        except Exception:
            pass
        return None

    def locate_edit(self, location: EditLocation | None, expected: str) -> TextTarget | None:
        """Find an edit only when the same control and exact text location are active."""
        if location is None:
            return None
        try:
            focus, element = self._focused_control()
            if focus != location.focus:
                return None
            selection = self._get_selection(element)
            if selection is None:
                return None
            span = selection.Clone()
            if selection.Compare(self._end_caret(selection)):
                span.MoveEndpointByUnit(_START, _CHAR, -len(expected), waitTime=0)
                if _comparable(span.GetText(-1)) != _comparable(expected):
                    # Providers may expose CRLF as either one or two character units.
                    span = span.FindText(expected, backward=True, ignoreCase=False)
                    if span is None or not selection.Compare(self._end_caret(span)):
                        return None
            actual = span.GetText(-1)
            if _comparable(actual) == _comparable(expected) and self._start_offset(span) == location.start:
                return TextTarget(focus, actual, selection, span, location.start)
        except Exception:
            pass
        return None

    def replace_text(self, target: TextTarget, replacement: str) -> tuple[bool, EditLocation | None]:
        """Replace a verified range, returning its location when the provider exposes one."""
        try:
            if not self._target_is_current(target):
                return False, None
            location = None
            if target.span is not None:
                if target.start is None:
                    return False, None
                if target.span.GetAttributeValue(auto.TextAttributeId.IsReadOnlyAttribute) is True:
                    return False, None
                location = EditLocation(target.focus, target.start)
            elif self._copy_selection(target.focus) != target.text:
                return False, None

            with clipboard.temporary_text(replacement) as owned:
                if not self._target_is_current(target):
                    return False, None
                if target.span is not None and not target.span.Select(waitTime=0):
                    return False, None
                if self._focused_control()[0] != target.focus:
                    return False, None
                if target.span is not None:
                    _, element = self._focused_control()
                    selected = self._get_selection(element)
                    if selected is None or not selected.Compare(target.span) or selected.GetText(-1) != target.text:
                        return False, None
                if clipboard.sequence_number() != owned[0]:
                    return False, None
                with self.keyboard_controller.pressed(Key.ctrl):
                    self.keyboard_controller.tap("v")
                if location is None:
                    time.sleep(0.08)
                else:
                    # Keep the paste text available until the target processes the input.
                    for _ in range(10):
                        if self.locate_edit(location, replacement) is not None:
                            break
                        time.sleep(0.02)
                    else:
                        return False, None
            return True, location
        except Exception:
            return False, None


def preserve_capitalization(original: str, candidate: str) -> str:
    """Match the capitalization pattern of the original word."""
    if not original or not candidate:
        return candidate
    if original.isupper():
        return candidate.upper()
    if original.istitle() or (original[0].isupper() and original[1:].islower()):
        return candidate.capitalize()
    return candidate.lower()
