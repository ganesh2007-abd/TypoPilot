
from __future__ import annotations

import threading
import time
import logging
from dataclasses import dataclass
from functools import partial
from typing import Callable

from config import TypoPilotConfig
from core.keyboard_manager import KeyboardManager
from core.text_handler import TextHandler, TextTarget, preserve_capitalization
from core.undo_manager import EditRecord, UndoManager
from nlp.sentence_corrector import SentenceCorrector
from nlp.spell_checker import SpellChecker
from nlp.style_transfer import StyleTransferEngine
from nlp.text_preprocessor import rewrite_lines


@dataclass
class ActiveSession:
    edit: EditRecord
    original_word: str
    candidates: list[str]
    current_index: int = 0
    last_active_time: float = 0.0

    def replacement_at(self, index: int) -> str:
        return self.edit.original.replace(self.original_word, self.candidates[index], 1)


class CorrectionManager:
    def __init__(
        self,
        config: TypoPilotConfig,
        keyboard_manager: KeyboardManager,
        text_handler: TextHandler | None = None,
        spell_checker: SpellChecker | None = None,
        undo_manager: UndoManager | None = None,
        sentence_corrector: SentenceCorrector | None = None,
        style_transfer: StyleTransferEngine | None = None,
    ):
        self.config = config
        self.keyboard_manager = keyboard_manager
        self.text_handler = text_handler or TextHandler()
        self.spell_checker = spell_checker or SpellChecker(config)
        self.undo_manager = undo_manager or UndoManager()
        self.sentence_corrector = sentence_corrector or SentenceCorrector(config, self.spell_checker)
        self.style_transfer = style_transfer or StyleTransferEngine(config)
        self._active_session: ActiveSession | None = None
        self._lock = threading.Lock()
        self.session_timeout = 8.0
        self.status_notifier: Callable[[str], None] | None = None

        keyboard_manager.on_word_correction_next = self.handle_next_prediction
        keyboard_manager.on_word_correction_prev = self.handle_prev_prediction
        keyboard_manager.on_cancel_restore = self.handle_cancel_restore
        keyboard_manager.on_sentence_correction = self.handle_sentence_correction
        keyboard_manager.on_tone_rewrite = self.rewrite_tone
        keyboard_manager.on_undo = self.handle_undo
        keyboard_manager.can_cancel = lambda: self.can_cancel

    @property
    def can_cancel(self) -> bool:
        session = self._active_session
        return session is not None and time.monotonic() - session.last_active_time <= self.session_timeout

    def _replace(self, target: TextTarget, replacement: str, input_revision: int):
        edit_allowed = partial(self.keyboard_manager.action_is_current, input_revision)
        if not edit_allowed():
            logging.getLogger(__name__).info("Edit cancelled before text handler: input or foreground changed")
            return False, None
        return self.text_handler.replace_text(target, replacement, edit_allowed)

    def _cycle(self, step: int, input_revision: int) -> bool:
        session = self._active_session
        if not self.can_cancel or session is None:
            self._active_session = None
            return False
        target = self.text_handler.locate_edit(session.edit.location, session.edit.replacement)
        if target is None:
            self._active_session = None
            return False

        index = (session.current_index + step) % len(session.candidates)
        replacement = session.replacement_at(index)
        if replacement != session.edit.replacement:
            applied, location = self._replace(target, replacement, input_revision)
            if not applied:
                self._active_session = None
                return True
            session.edit.replacement = replacement
            session.edit.location = location
            session.current_index = index
        session.last_active_time = time.monotonic()
        return True

    def handle_next_prediction(self) -> None:
        if not self.config.enabled:
            return
        with self._lock:
            input_revision = self.keyboard_manager.action_revision
            if self._cycle(1, input_revision):
                return
            selection_allowed = partial(self.keyboard_manager.action_is_current, input_revision)
            detected = self.text_handler.detect_word_at_cursor(selection_allowed)
            if detected is None:
                self._notify("NO EDITABLE WORD")
                return
            target = detected.target
            word = detected.raw_word
            applied = False
            try:
                if self.spell_checker.is_correct(word):
                    self._notify("WORD ALREADY KNOWN")
                    return
                candidates = self.spell_checker.get_suggestions(
                    word, context_before=detected.context_before, max_suggestions=self.config.max_suggestions,
                )
                if self.config.case_sensitive_preservation:
                    candidates = [preserve_capitalization(word, item) for item in candidates]
                candidates = list(dict.fromkeys(item for item in candidates if item != word))
                if not candidates:
                    self._notify("NO SUGGESTIONS")
                    return
                replacement = target.text.replace(word, candidates[0], 1)
                applied, location = self._replace(target, replacement, input_revision)
                if applied and location is not None:
                    edit = EditRecord(target.text, replacement, location)
                    self.undo_manager.record(edit)
                    self._active_session = ActiveSession(
                        edit, word, candidates, last_active_time=time.monotonic(),
                    )
                    self._notify("WORD CORRECTED")
                elif not applied:
                    self._notify("EDIT SKIPPED")
            finally:
                if not applied and target.span is None:
                    self.text_handler.release_fallback_selection(target.focus, target.text, selection_allowed)

    def handle_prev_prediction(self) -> None:
        if self.config.enabled:
            with self._lock:
                self._cycle(-1, self.keyboard_manager.action_revision)

    def handle_cancel_restore(self) -> None:
        if not self.config.enabled:
            return
        with self._lock:
            session = self._active_session
            if session is not None and self.can_cancel and session.edit is self.undo_manager.peek_last():
                self._undo_last(self.keyboard_manager.action_revision)
            self._active_session = None

    def handle_sentence_correction(self) -> None:
        if self.config.sentence_correction_enabled:
            self._rewrite_selection(self.sentence_corrector.correct_text, "GRAMMAR CORRECTED")

    def rewrite_tone(self) -> None:
        if self.config.tone_correction_enabled:
            self._rewrite_selection(self.style_transfer.transfer_tone, "TONE REWRITTEN")

    def _rewrite_selection(self, rewrite: Callable[[str], str], status: str) -> None:
        if not self.config.enabled:
            return
        with self._lock:
            input_revision = self.keyboard_manager.action_revision
            edit_allowed = partial(self.keyboard_manager.action_is_current, input_revision)
            if not edit_allowed():
                return
            target = self.text_handler.get_selected_text()
            if target is None:
                self._notify("SELECT TEXT FIRST")
                return
            try:
                replacement = rewrite_lines(target.text, rewrite, should_continue=edit_allowed)
            except Exception as error:
                print(f"[TypoPilot] {status} failed: {error}")
                return
            if not replacement or replacement == target.text:
                self._notify("NO CHANGES")
                return
            applied, location = self._replace(target, replacement, input_revision)
            if applied:
                self._active_session = None
                if location is not None:
                    self.undo_manager.record(EditRecord(target.text, replacement, location))
                self._notify(status)
            else:
                self._notify("EDIT SKIPPED")

    def _undo_last(self, input_revision: int) -> bool:
        edit = self.undo_manager.peek_last()
        if edit is None:
            return False
        target = self.text_handler.locate_edit(edit.location, edit.replacement)
        if target is None or not self._replace(target, edit.original, input_revision)[0]:
            return False
        self.undo_manager.pop_last()
        self._active_session = None
        return True

    def handle_undo(self) -> None:
        if self.config.enabled:
            with self._lock:
                if self._undo_last(self.keyboard_manager.action_revision):
                    self._notify("UNDO")

    def _notify(self, status: str) -> None:
        logging.getLogger(__name__).info("Correction status=%s", status)
        if self.status_notifier:
            self.status_notifier(status)
