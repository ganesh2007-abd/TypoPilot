"""Unit tests for UI components (Tray Icon, Floating Widget & Settings Window)."""

import os
import pytest
from PyQt6.QtWidgets import QApplication

from config import TypoPilotConfig
from core.startup_manager import StartupManager
from ui.floating_widget import FloatingWidget
from ui.tray_manager import create_tray_icon
from ui.settings_window import SettingsWindow


@pytest.fixture(scope="session")
def qapp():
    # Use offscreen platform for headless test execution
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_tray_icon_generation(qapp):
    icon_enabled = create_tray_icon(enabled=True)
    assert not icon_enabled.isNull()

    icon_disabled = create_tray_icon(enabled=False)
    assert not icon_disabled.isNull()


def test_settings_window_initialization(qapp):
    cfg = TypoPilotConfig(
        word_correction_shortcut="F4",
        max_edit_distance=3,
    )
    window = SettingsWindow(cfg)
    assert window.word_shortcut_input.text() == "F4"
    assert window.edit_distance_spin.value() == 3


def test_settings_persist_rebound_tone_and_undo_shortcuts(qapp, monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    save = TypoPilotConfig.save
    monkeypatch.setattr(TypoPilotConfig, "save", lambda self: save(self, config_path))
    monkeypatch.setattr(StartupManager, "is_startup_enabled", lambda: False)
    cfg = TypoPilotConfig(max_edit_distance=1, prefix_length=2)
    window = SettingsWindow(cfg)
    window.edit_distance_spin.setValue(3)
    window.tone_shortcut_input.setText("F8")
    window.undo_shortcut_input.setText("Ctrl+Shift+Z")
    window._on_save()

    saved = TypoPilotConfig.load(config_path)
    assert (saved.tone_correction_shortcut, saved.undo_shortcut) == ("F8", "Ctrl+Shift+Z")
    assert cfg == saved
    assert saved.prefix_length > saved.max_edit_distance


def test_floating_widget_initialization_and_toggle(qapp, monkeypatch):
    monkeypatch.setattr(TypoPilotConfig, "save", lambda self: True)
    cfg = TypoPilotConfig(enabled=True)
    widget = FloatingWidget(cfg)

    # Initial state
    assert widget.status_label.text() == "● ACTIVE"
    assert widget.toggle_btn.text() == "PAUSE"

    # Toggle to paused
    widget._on_toggle_clicked()
    assert cfg.enabled is False
    assert widget.status_label.text() == "● PAUSED"
    assert widget.toggle_btn.text() == "RESUME"

    # Toggle back to active
    widget._on_toggle_clicked()
    assert cfg.enabled is True
    assert widget.status_label.text() == "● ACTIVE"
    assert widget.toggle_btn.text() == "PAUSE"
