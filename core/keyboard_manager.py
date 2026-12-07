
from __future__ import annotations

import threading
import logging
from typing import Callable

import uiautomation as auto
import win32api
import win32con
import win32gui
from pynput import keyboard
from pynput.keyboard import Key, KeyCode

from config import TypoPilotConfig

_MODIFIERS = {
    Key.ctrl: Key.ctrl_l, Key.ctrl_l: Key.ctrl_l, Key.ctrl_r: Key.ctrl_l,
    Key.alt: Key.alt_l, Key.alt_l: Key.alt_l, Key.alt_r: Key.alt_l, Key.alt_gr: Key.alt_l,
    Key.shift: Key.shift, Key.shift_l: Key.shift, Key.shift_r: Key.shift,
    Key.cmd: Key.cmd, Key.cmd_l: Key.cmd, Key.cmd_r: Key.cmd,
}
_SPECIAL_KEYS = {key.value.vk: key for key in Key if key is not Key.alt_gr}
_BINDINGS = {
    "word_correction_next": "word_correction_shortcut",
    "word_correction_prev": "word_correction_prev_shortcut",
    "sentence_correction": "sentence_correction_shortcut",
    "tone_rewrite": "tone_correction_shortcut",
    "undo": "undo_shortcut",
    "cancel_restore": "cancel_shortcut",
}
_log = logging.getLogger(__name__)


def normalize_key(key: Key | KeyCode | None) -> Key | KeyCode | None:
    if isinstance(key, KeyCode) and key.char is not None:
        char = key.char.lower()
        if len(char) != 1 or not char.isascii() or not char.isalnum():
            return None
        vk = win32api.VkKeyScan(char)
        return KeyCode.from_vk(vk) if 0 <= vk < 0x100 else None
    return _MODIFIERS.get(key, key)


def parse_hotkey_string(shortcut: str) -> frozenset[Key | KeyCode]:
    if not isinstance(shortcut, str):
        return frozenset()
    aliases = {"control": "ctrl", "escape": "esc", "win": "cmd", "windows": "cmd"}
    keys = []
    for part in shortcut.lower().split("+"):
        name = part.strip()
        key = getattr(Key, aliases.get(name, name), None)
        if not isinstance(key, Key):
            key = KeyCode.from_char(name) if len(name) == 1 else None
        key = normalize_key(key)
        if key is None or key in keys:
            return frozenset()
        keys.append(key)

    triggers = [key for key in keys if key not in _MODIFIERS.values()]
    if len(triggers) != 1:
        return frozenset()
    if len(keys) == 1 and isinstance(triggers[0], KeyCode):
        return frozenset()
    return frozenset(keys)


class KeyboardManager:
    def __init__(self, config: TypoPilotConfig):
        self.config = config
        self._listener = None
        self._lock = threading.Lock()
        self._current_keys = set()
        self._suppressed_keys = set()
        self._pending: tuple[frozenset, Callable, int] | None = None
        self._busy = False
        self.stopping = False
        self._input_revision = 0
        self._dispatch_revision: int | None = None
        self._dispatch_hwnd: int | None = None
        self.can_cancel: Callable[[], bool] = lambda: False

        self.on_word_correction_next = None
        self.on_word_correction_prev = None
        self.on_sentence_correction = None
        self.on_tone_rewrite = None
        self.on_undo = None
        self.on_cancel_restore = None
        self.reload_bindings()

    def reload_bindings(self) -> None:
        with self._lock:
            self._hotkey_bindings = {
                action: parse_hotkey_string(getattr(self.config, field))
                for action, field in _BINDINGS.items()
            }
            self._pending = None
            self._input_revision += 1

    def start(self) -> None:
        if self._listener is not None and self._listener.is_alive():
            return
        with self._lock:
            self._current_keys.clear()
            self._suppressed_keys.clear()
        self.stopping = False
        self._listener = keyboard.Listener(win32_event_filter=self._win32_filter)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        self.stopping = True
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self.reset_state()

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    @property
    def input_revision(self) -> int:
        with self._lock:
            return self._input_revision

    @property
    def action_revision(self) -> int:
        with self._lock:
            return self._input_revision if self._dispatch_revision is None else self._dispatch_revision

    def reset_state(self) -> None:
        with self._lock:
            self._pending = None
            self._input_revision += 1

    def action_is_current(self, revision: int) -> bool:
        with self._lock:
            return (self.config.enabled and not self.stopping and revision == self._input_revision
                    and (self._dispatch_hwnd is None or self._dispatch_hwnd == win32gui.GetForegroundWindow()))

    def _win32_filter(self, message, data):
        if data.vkCode == Key.f5.value.vk:
            _log.info("F5 event message=%s injected=%s enabled=%s busy=%s",
                      message, bool(data.flags & 0x12), self.config.enabled, self._busy)
        if data.flags & 0x12:
            return False
        key = _SPECIAL_KEYS.get(data.vkCode, KeyCode.from_vk(data.vkCode))
        if message in (win32con.WM_KEYDOWN, win32con.WM_SYSKEYDOWN):
            handled = self._on_press(key)
        elif message in (win32con.WM_KEYUP, win32con.WM_SYSKEYUP):
            handled = self._on_release(key)
        else:
            handled = False
        listener = self._listener
        if handled and listener is not None:
            listener.suppress_event()
        return False

    def _on_press(self, raw_key: Key | KeyCode | None) -> bool:
        key = normalize_key(raw_key)
        if key is None:
            return False
        with self._lock:
            self._input_revision += 1
            if raw_key in self._current_keys:
                return raw_key in self._suppressed_keys
            self._current_keys.add(raw_key)
            self._pending = None
            if self.stopping or not self.config.enabled or self._busy or key in _MODIFIERS.values():
                return False
            pressed = {normalize_key(item) for item in self._current_keys}
            for action, binding in self._hotkey_bindings.items():
                if not binding or binding != pressed:
                    continue
                callback = getattr(self, f"on_{action}")
                if callback is None or not self._action_enabled(action):
                    continue
                self._pending = (binding, callback, win32gui.GetForegroundWindow())
                _log.info("Shortcut matched action=%s", action)
                if action == "cancel_restore" and binding == {Key.esc}:
                    return False
                self._suppressed_keys.add(raw_key)
                return True
            return False

    def _action_enabled(self, action: str) -> bool:
        if action == "sentence_correction":
            return self.config.sentence_correction_enabled
        if action == "tone_rewrite":
            return self.config.tone_correction_enabled
        if action == "cancel_restore":
            return self.can_cancel()
        return True

    def _on_release(self, raw_key: Key | KeyCode | None) -> bool:
        with self._lock:
            self._current_keys.discard(raw_key)
            handled = raw_key in self._suppressed_keys
            self._suppressed_keys.discard(raw_key)
            if self._pending is not None:
                binding, callback, hwnd = self._pending
                if not any(normalize_key(key) in binding for key in self._current_keys):
                    self._pending = None
                    if (self.config.enabled and not self.stopping and not self._busy
                            and win32gui.GetForegroundWindow() == hwnd):
                        self._busy = True
                        revision = self._dispatch_revision = self._input_revision
                        self._dispatch_hwnd = hwnd

                        def run_if_current():
                            if self.action_is_current(revision):
                                return callback()
                        self._trigger_callback(run_if_current)
            return handled

    def _trigger_callback(self, callback: Callable) -> None:
        def run():
            try:
                with auto.UIAutomationInitializerInThread():
                    callback()
            except Exception:
                _log.exception("Shortcut action failed")
            finally:
                with self._lock:
                    self._busy = False
                    self._dispatch_revision = None
                    self._dispatch_hwnd = None

        threading.Thread(target=run, daemon=True).start()
