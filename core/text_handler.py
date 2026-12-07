
from __future__ import annotations

import re
import time
import logging
from dataclasses import dataclass
from typing import Callable
from uuid import uuid4

import uiautomation as auto
from pynput.keyboard import Controller, Key

from core import clipboard
from core.text_input import type_unicode

_START = auto.TextPatternRangeEndpoint.Start
_END = auto.TextPatternRangeEndpoint.End
_CHAR = auto.TextUnit.Character
_WORD = r"\w+(?:['’\-]\w+)*"
_MAX_SELECTION = 16000
Focus = tuple[int, tuple[int, ...]]


@dataclass
class TextTarget:

    focus: Focus
    text: str
    selection: auto.TextRange | None = None
    span: auto.TextRange | None = None
    start: int | None = None


@dataclass(frozen=True)
class EditLocation:

    focus: Focus
    start: int


@dataclass
class DetectedWord:
    target: TextTarget
    raw_word: str
    context_before: str = ""


def split_word_and_punctuation(token: str) -> tuple[str, str, str]:
    match = re.fullmatch(rf"([^\w\s]*?)({_WORD})([^\w\s]*?)", token)
    if match:
        return match.group(1), match.group(2), match.group(3)
    return "", token.strip(), ""


def _comparable(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _utf16_units(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


class TextHandler:
    def __init__(self):
        self.keyboard_controller = Controller()

    def _focused_control(self):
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
        pattern = element.GetPattern(auto.PatternId.TextPattern)
        ranges = pattern.GetSelection() if pattern is not None else None
        if ranges and len(ranges) != 1:
            raise ValueError("Multiple selections cannot be edited as a single range")
        return ranges[0] if ranges else None

    @staticmethod
    def _can_use_fallback(element) -> bool:
        if element.ControlType != auto.ControlType.EditControl:
            return False
        value = element.GetPattern(auto.PatternId.ValuePattern)
        return value is None or not value.IsReadOnly

    @staticmethod
    def _start_offset(span):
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

    def detect_word_at_cursor(self, edit_allowed: Callable[[], bool] = lambda: True) -> DetectedWord | None:
        try:
            focus, element = self._focused_control()
            if focus is None:
                return None
            selection = self._get_selection(element)
            if selection is not None:
                return self._detect_uia_word(focus, selection)
            if self._can_use_fallback(element):
                return self._detect_fallback_word(focus, edit_allowed)
            return None
        except Exception:
            return None

    def _detect_uia_word(self, focus, selection) -> DetectedWord | None:
        if not selection.Compare(self._end_caret(selection)):
            return None
        before, after = selection.Clone(), selection.Clone()
        before_count = -before.MoveEndpointByUnit(_START, _CHAR, -80, waitTime=0)
        after_count = after.MoveEndpointByUnit(_END, _CHAR, 80, waitTime=0)
        left, right = before.GetText(-1) or "", after.GetText(-1) or ""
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
        exact = nearby[word_start:end]
        before_caret, after_caret = nearby[word_start:caret], nearby[caret:end]
        for left_units, right_units in dict.fromkeys((
            (len(before_caret), len(after_caret)), (_utf16_units(before_caret), _utf16_units(after_caret)),
        )):
            span = selection.Clone()
            span.MoveEndpointByUnit(_START, _CHAR, -left_units, waitTime=0)
            span.MoveEndpointByUnit(_END, _CHAR, right_units, waitTime=0)
            if span.GetText(-1) == exact:
                break
        else:
            return None

        return DetectedWord(
            TextTarget(focus, exact, selection, span, self._start_offset(span)),
            word,
            context_before=left[:word_start].strip(),
        )

    def _detect_fallback_word(self, focus, edit_allowed) -> DetectedWord | None:
        if (not edit_allowed() or self._copy_selection(focus) != "" or not edit_allowed()
                or self._focused_control()[0] != focus):
            return None
        with self.keyboard_controller.pressed(Key.ctrl, Key.shift):
            self.keyboard_controller.tap(Key.left)
        time.sleep(0.025)
        text = self._copy_selection(focus)
        if text:
            stripped = text.strip()
            _, word, _ = split_word_and_punctuation(stripped)
            if re.fullmatch(_WORD, word) and any(char.isalpha() for char in word):
                return DetectedWord(TextTarget(focus, text), word)
            self.release_fallback_selection(focus, text, edit_allowed)
        return None

    def release_fallback_selection(self, focus: Focus, expected: str, edit_allowed: Callable[[], bool]) -> None:
        if (edit_allowed() and self._copy_selection(focus) == expected and edit_allowed()
                and self._focused_control()[0] == focus):
            self.keyboard_controller.tap(Key.right)

    def get_selected_text(self) -> TextTarget | None:
        try:
            focus, element = self._focused_control()
            if focus is None:
                return None
            selection = self._get_selection(element)
            if selection is not None:
                text = selection.GetText(_MAX_SELECTION + 1)
                if len(text) <= _MAX_SELECTION and text.strip():
                    return TextTarget(focus, text, selection, selection, self._start_offset(selection))
                return None
            if self._can_use_fallback(element):
                text = self._copy_selection(focus)
                if text and len(text) <= _MAX_SELECTION and text.strip():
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
                if clipboard.sequence_number() == owned[0]:
                    return ""
                copied, sequence = clipboard.read_text(focus[0])
                if sequence is not None and sequence != owned[0]:
                    owned[0] = sequence
                    if copied != sentinel and self._focused_control()[0] == focus:
                        return copied
        except Exception:
            pass
        return None

    def locate_edit(self, location: EditLocation | None, expected: str) -> TextTarget | None:
        if location is None:
            return None
        try:
            focus, element = self._focused_control()
            if focus != location.focus:
                return None
            selection = self._get_selection(element)
            if selection is None:
                return None
            normalized = _comparable(expected)
            if selection.Compare(self._end_caret(selection)):
                span = self._range_before_caret(selection, expected, normalized)
                if span is None:
                    return None
            else:
                span = selection.Clone()
            actual = span.GetText(_MAX_SELECTION + 1)
            if len(actual) > _MAX_SELECTION:
                return None
            if _comparable(actual) == normalized and self._start_offset(span) == location.start:
                return TextTarget(focus, actual, selection, span, location.start)
        except Exception:
            pass
        return None

    def _range_before_caret(self, selection, expected: str, normalized: str):
        variants = dict.fromkeys((expected, normalized, normalized.replace("\n", "\r"),
                                 normalized.replace("\n", "\r\n")))
        lengths = {len(text) for text in variants} | {_utf16_units(text) for text in variants}
        for length in sorted(lengths):
            span = selection.Clone()
            span.MoveEndpointByUnit(_START, _CHAR, -length, waitTime=0)
            if _comparable(span.GetText(-1)) == normalized:
                return span
        for text in variants:
            matched = span.FindText(text, backward=True, ignoreCase=False)
            if matched is not None and selection.Compare(self._end_caret(matched)):
                return matched
        return None

    def replace_text(
        self, target: TextTarget, replacement: str, edit_allowed: Callable[[], bool],
    ) -> tuple[bool, EditLocation | None]:
        if len(replacement) > _MAX_SELECTION or "\0" in replacement:
            return False, None
        try:
            if not self._target_is_current(target):
                logging.getLogger(__name__).info("Edit rejected: target changed before replacement")
                return False, None
            location = None
            if target.span is not None:
                if target.start is None:
                    return False, None
                if target.span.GetAttributeValue(auto.TextAttributeId.IsReadOnlyAttribute) is True:
                    logging.getLogger(__name__).info("Edit rejected: provider reports read-only")
                    return False, None
                location = EditLocation(target.focus, target.start)
            elif self._copy_selection(target.focus) != target.text:
                return False, None

            with clipboard.temporary_text(replacement) as owned:
                if not self._target_is_current(target) or not edit_allowed():
                    logging.getLogger(__name__).info("Edit rejected: target or input changed after clipboard preparation")
                    return False, None
                if target.span is not None and not target.span.Select(waitTime=0):
                    logging.getLogger(__name__).info("Edit rejected: provider could not select range")
                    return False, None
                if self._focused_control()[0] != target.focus:
                    logging.getLogger(__name__).info("Edit rejected: focused control changed after selection")
                    return False, None
                if target.span is not None:
                    _, element = self._focused_control()
                    selected = self._get_selection(element)
                    if selected is None or not selected.Compare(target.span) or selected.GetText(-1) != target.text:
                        logging.getLogger(__name__).info("Edit rejected: selected range did not match original")
                        return False, None
                if clipboard.sequence_number() != owned[0] or not edit_allowed():
                    logging.getLogger(__name__).info("Edit rejected: clipboard ownership or input changed")
                    return False, None
                with self.keyboard_controller.pressed(Key.ctrl):
                    self.keyboard_controller.tap("v")
                if location is None:
                    time.sleep(0.08)
                else:
                    for _ in range(10):
                        if self.locate_edit(location, replacement) is not None:
                            break
                        time.sleep(0.02)
                    else:
                        logging.getLogger(__name__).info("Paste delivered but replacement could not be verified")
                        return False, None
            return True, location
        except clipboard.UnsupportedClipboardFormat:
            logging.getLogger(__name__).info("Using Unicode insertion for unsupported clipboard format")
            return self._replace_without_clipboard(target, replacement, edit_allowed)
        except Exception:
            logging.getLogger(__name__).exception("Text replacement failed")
            return False, None

    def _replace_without_clipboard(self, target, replacement, edit_allowed):
        try:
            if target.span is None or target.start is None or any(c in replacement for c in "\r\n\t"):
                logging.getLogger(__name__).info("Unicode edit rejected: missing text range or control characters")
                return False, None
            if not edit_allowed() or not self._target_is_current(target):
                logging.getLogger(__name__).info("Unicode edit rejected: stale target")
                return False, None
            if not target.span.Select(waitTime=0):
                logging.getLogger(__name__).info("Unicode edit rejected: selection failed")
                return False, None
            focus, element = self._focused_control()
            selected = self._get_selection(element) if focus == target.focus else None
            if (selected is None or not selected.Compare(target.span)
                    or selected.GetText(-1) != target.text or not edit_allowed()):
                logging.getLogger(__name__).info("Unicode edit rejected: selected text or input changed")
                return False, None
            type_unicode(replacement)
            location = EditLocation(target.focus, target.start)
            for _ in range(10):
                if self.locate_edit(location, replacement) is not None:
                    return True, location
                time.sleep(0.02)
            logging.getLogger(__name__).info("Unicode text delivered but replacement could not be verified")
        except Exception:
            logging.getLogger(__name__).exception("Unicode insertion failed")
            pass
        return False, None


def preserve_capitalization(original: str, candidate: str) -> str:
    if not original or not candidate:
        return candidate
    if original.isupper():
        return candidate.upper()
    if original.istitle() or (original[0].isupper() and original[1:].islower()):
        return candidate.capitalize()
    return candidate.lower()
