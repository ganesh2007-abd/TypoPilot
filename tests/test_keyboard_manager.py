
from types import SimpleNamespace

import pytest
import win32con
from pynput.keyboard import Key, KeyCode

from config import TypoPilotConfig
from core.keyboard_manager import KeyboardManager, normalize_key, parse_hotkey_string


def test_parse_hotkeys():
    assert parse_hotkey_string("F2") == {Key.f2}
    assert parse_hotkey_string("Shift+F2") == {Key.shift, Key.f2}
    assert parse_hotkey_string("Ctrl+F2") == {Key.ctrl_l, Key.f2}
    assert parse_hotkey_string("Esc") == {Key.esc}
    assert not parse_hotkey_string("Ctrl+NoSuchKey")
    assert not parse_hotkey_string("Ctrl+")
    assert not parse_hotkey_string("Z")


def test_normalize_key():
    assert normalize_key(Key.ctrl_r) == Key.ctrl_l
    assert normalize_key(Key.alt_r) == Key.alt_l
    assert normalize_key(Key.shift_r) == Key.shift
    assert normalize_key(KeyCode.from_char("Z")) == KeyCode.from_vk(90)


class Suppressed(Exception):
    pass


def test_configured_chord_suppresses_only_its_trigger_and_runs_after_release(monkeypatch):
    cfg = TypoPilotConfig(tone_correction_shortcut="Ctrl+Alt+F5")
    manager = KeyboardManager(cfg)
    callbacks = []
    monkeypatch.setattr(manager, "_trigger_callback", callbacks.append)

    def suppress():
        raise Suppressed()

    manager._listener = SimpleNamespace(suppress_event=suppress)
    actions = []
    manager.on_tone_rewrite = lambda: actions.append("tone")

    def event(message, key, flags=0):
        return manager._win32_filter(message, SimpleNamespace(vkCode=key.value.vk, flags=flags))

    for key in (Key.f3, Key.f4, Key.f5, Key.f6):
        assert event(win32con.WM_KEYDOWN, key) is False
        assert event(win32con.WM_KEYUP, key) is False
    assert callbacks == []
    event(win32con.WM_KEYDOWN, Key.ctrl_r)
    event(win32con.WM_SYSKEYDOWN, Key.alt_l)
    for message in (win32con.WM_SYSKEYDOWN, win32con.WM_SYSKEYDOWN, win32con.WM_SYSKEYUP):
        with pytest.raises(Suppressed):
            event(message, Key.f5)
    assert callbacks == []
    event(win32con.WM_SYSKEYUP, Key.alt_l)
    assert callbacks == []
    event(win32con.WM_KEYUP, Key.ctrl_r)
    callbacks.pop()()
    assert actions == ["tone"]

    manager._busy = False
    cfg.tone_correction_shortcut = "F8"
    manager.reload_bindings()
    assert event(win32con.WM_KEYDOWN, Key.f8, flags=0x10) is False
    assert callbacks == []
    with pytest.raises(Suppressed):
        event(win32con.WM_KEYDOWN, Key.f8)
    cfg.enabled = False
    manager.reset_state()
    with pytest.raises(Suppressed):
        event(win32con.WM_KEYUP, Key.f8)
    assert callbacks == []


def test_sentence_and_previous_bindings_do_not_trigger_the_bare_word_action(monkeypatch):
    cfg = TypoPilotConfig(word_correction_prev_shortcut="Shift+F2", sentence_correction_shortcut="Ctrl+F2")
    manager = KeyboardManager(cfg)
    dispatched = []
    monkeypatch.setattr(manager, "_trigger_callback", dispatched.append)
    manager.on_word_correction_next = lambda: "next"
    manager.on_word_correction_prev = lambda: "previous"
    manager.on_sentence_correction = lambda: "sentence"

    for modifier, expected in ((Key.shift_r, "previous"), (Key.ctrl_r, "sentence")):
        assert not manager._on_press(modifier)
        assert manager._on_press(Key.f2)
        assert manager._on_release(Key.f2)
        assert dispatched == []
        assert not manager._on_release(modifier)
        assert dispatched.pop()() == expected
        manager._busy = False

    cfg.sentence_correction_enabled = False
    manager._on_press(Key.ctrl_r)
    assert not manager._on_press(Key.f2)
    manager._on_release(Key.f2)
    manager._on_release(Key.ctrl_r)
    assert dispatched == []


@pytest.mark.parametrize(("key", "action"), [
    (Key.f2, "word_correction_next"), (Key.f3, "word_correction_prev"),
    (Key.f4, "sentence_correction"), (Key.f5, "tone_rewrite"),
    (Key.f6, "undo"), (Key.f7, "cancel_restore"),
])
def test_function_key_defaults_dispatch_each_action_on_release(monkeypatch, key, action):
    manager = KeyboardManager(TypoPilotConfig())
    manager.can_cancel = lambda: True
    queued, actions = [], []
    monkeypatch.setattr(manager, "_trigger_callback", queued.append)
    setattr(manager, f"on_{action}", lambda: actions.append(action))
    assert manager._on_press(key)
    assert queued == []
    assert manager._on_release(key)
    queued.pop()()
    assert actions == [action]


@pytest.mark.parametrize("interruption", ["typing", "pause_resume", "settings_save"])
def test_queued_hotkey_expires_when_user_context_changes(monkeypatch, interruption):
    manager = KeyboardManager(TypoPilotConfig())
    queued, actions = [], []
    monkeypatch.setattr(manager, "_trigger_callback", queued.append)
    manager.on_word_correction_next = lambda: actions.append("correct")
    assert manager._on_press(Key.f2)
    assert manager._on_release(Key.f2)
    if interruption == "typing":
        manager._on_press(Key.left)
        manager._on_release(Key.left)
    elif interruption == "pause_resume":
        manager.config.enabled = False
        manager.reset_state()
        manager.config.enabled = True
        manager.reset_state()
    else:
        manager.reload_bindings()
    queued.pop()()
    assert actions == []
