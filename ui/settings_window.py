"""Settings window for TypoPilot.

Provides a clean, compact settings dialog to configure shortcuts, NLP parameters, and general behavior.
"""

from __future__ import annotations

from dataclasses import replace

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import TypoPilotConfig
from core.keyboard_manager import parse_hotkey_string
from core.startup_manager import StartupManager


class SettingsWindow(QDialog):
    """Compact settings dialog for TypoPilot."""

    settings_saved = pyqtSignal(TypoPilotConfig)

    def __init__(self, config: TypoPilotConfig, parent: QWidget | None = None):
        super().__init__(parent)
        self.config = config

        self.setWindowTitle("TypoPilot - Settings")
        self.setFixedSize(480, 420)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)

        self._init_ui()
        self.load_values()

    def _init_ui(self) -> None:
        main_layout = QVBoxLayout(self)

        # Tabs for clean grouping
        tabs = QTabWidget(self)

        # Tab 1: Shortcuts
        shortcuts_tab = QWidget()
        shortcuts_layout = QVBoxLayout(shortcuts_tab)

        shortcuts_group = QGroupBox("Global Keyboard Shortcuts")
        shortcuts_form = QFormLayout(shortcuts_group)

        self.word_shortcut_input = QLineEdit()
        self.word_shortcut_input.setPlaceholderText("e.g. F2")
        shortcuts_form.addRow("Next Prediction / Activate:", self.word_shortcut_input)

        self.word_prev_shortcut_input = QLineEdit()
        self.word_prev_shortcut_input.setPlaceholderText("e.g. Shift+F2")
        shortcuts_form.addRow("Previous Prediction:", self.word_prev_shortcut_input)

        self.sentence_shortcut_input = QLineEdit()
        self.sentence_shortcut_input.setPlaceholderText("e.g. Ctrl+F2")
        shortcuts_form.addRow("Sentence Correction:", self.sentence_shortcut_input)

        self.tone_shortcut_input = QLineEdit()
        self.tone_shortcut_input.setPlaceholderText("e.g. Ctrl+Alt+F5")
        shortcuts_form.addRow("Professional Tone:", self.tone_shortcut_input)

        self.undo_shortcut_input = QLineEdit()
        self.undo_shortcut_input.setPlaceholderText("e.g. Ctrl+Alt+Z")
        shortcuts_form.addRow("Undo Last Correction:", self.undo_shortcut_input)

        self.cancel_shortcut_input = QLineEdit()
        self.cancel_shortcut_input.setPlaceholderText("e.g. Esc")
        shortcuts_form.addRow("Restore Original Word:", self.cancel_shortcut_input)

        shortcuts_layout.addWidget(shortcuts_group)
        shortcuts_layout.addStretch()
        tabs.addTab(shortcuts_tab, "Shortcuts")

        # Tab 2: NLP Settings
        nlp_tab = QWidget()
        nlp_layout = QVBoxLayout(nlp_tab)

        word_nlp_group = QGroupBox("Word Correction (SymSpell)")
        word_nlp_form = QFormLayout(word_nlp_group)

        self.edit_distance_spin = QSpinBox()
        self.edit_distance_spin.setRange(1, 3)
        self.edit_distance_spin.setValue(2)
        word_nlp_form.addRow("Max Edit Distance:", self.edit_distance_spin)

        self.max_suggestions_spin = QSpinBox()
        self.max_suggestions_spin.setRange(1, 10)
        self.max_suggestions_spin.setValue(5)
        word_nlp_form.addRow("Max Suggestions to Cycle:", self.max_suggestions_spin)

        self.case_preservation_cb = QCheckBox("Preserve original capitalization (Title / UPPER / lower)")
        word_nlp_form.addRow(self.case_preservation_cb)

        nlp_layout.addWidget(word_nlp_group)

        sentence_nlp_group = QGroupBox("Sentence Correction (Grammar)")
        sentence_nlp_form = QFormLayout(sentence_nlp_group)

        self.sentence_enabled_cb = QCheckBox("Enable sentence & paragraph grammar correction")
        sentence_nlp_form.addRow(self.sentence_enabled_cb)

        self.tone_enabled_cb = QCheckBox("Enable professional tone rewriting")
        sentence_nlp_form.addRow(self.tone_enabled_cb)

        self.gpu_cb = QCheckBox("Use GPU acceleration when available (Phase 8)")
        sentence_nlp_form.addRow(self.gpu_cb)

        nlp_layout.addWidget(sentence_nlp_group)
        nlp_layout.addStretch()
        tabs.addTab(nlp_tab, "NLP Engine")

        # Tab 3: General Behavior
        general_tab = QWidget()
        general_layout = QVBoxLayout(general_tab)

        general_group = QGroupBox("Behavior & Notifications")
        general_form = QFormLayout(general_group)

        self.enabled_cb = QCheckBox("TypoPilot Active (Enabled)")
        general_form.addRow(self.enabled_cb)

        self.startup_cb = QCheckBox("Start TypoPilot automatically with Windows")
        general_form.addRow(self.startup_cb)

        self.notifications_cb = QCheckBox("Show tray balloon notifications on status changes")
        general_form.addRow(self.notifications_cb)

        general_layout.addWidget(general_group)
        general_layout.addStretch()
        tabs.addTab(general_tab, "General")

        main_layout.addWidget(tabs)

        # Dialog Buttons (Save / Cancel)
        buttons_layout = QHBoxLayout()
        buttons_layout.addStretch()

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        buttons_layout.addWidget(self.cancel_button)

        self.save_button = QPushButton("Save Settings")
        self.save_button.setDefault(True)
        self.save_button.clicked.connect(self._on_save)
        buttons_layout.addWidget(self.save_button)

        main_layout.addLayout(buttons_layout)

    def load_values(self) -> None:
        """Populates UI widgets with current configuration."""
        self.word_shortcut_input.setText(self.config.word_correction_shortcut)
        self.word_prev_shortcut_input.setText(self.config.word_correction_prev_shortcut)
        self.sentence_shortcut_input.setText(self.config.sentence_correction_shortcut)
        self.tone_shortcut_input.setText(self.config.tone_correction_shortcut)
        self.undo_shortcut_input.setText(self.config.undo_shortcut)
        self.cancel_shortcut_input.setText(self.config.cancel_shortcut)

        self.edit_distance_spin.setValue(self.config.max_edit_distance)
        self.max_suggestions_spin.setValue(self.config.max_suggestions)
        self.case_preservation_cb.setChecked(self.config.case_sensitive_preservation)

        self.sentence_enabled_cb.setChecked(self.config.sentence_correction_enabled)
        self.tone_enabled_cb.setChecked(self.config.tone_correction_enabled)
        self.gpu_cb.setChecked(self.config.use_gpu_if_available)

        self.enabled_cb.setChecked(self.config.enabled)
        self.startup_cb.setChecked(StartupManager.is_startup_enabled())
        self.notifications_cb.setChecked(self.config.tray_notifications)

    def _on_save(self) -> None:
        """Persists values to config object and saves to disk."""
        fields = {
            "word_correction_shortcut": self.word_shortcut_input,
            "word_correction_prev_shortcut": self.word_prev_shortcut_input,
            "sentence_correction_shortcut": self.sentence_shortcut_input,
            "tone_correction_shortcut": self.tone_shortcut_input,
            "undo_shortcut": self.undo_shortcut_input,
            "cancel_shortcut": self.cancel_shortcut_input,
        }
        defaults = TypoPilotConfig()
        shortcuts = {
            name: widget.text().strip() or getattr(defaults, name)
            for name, widget in fields.items()
        }
        bindings = [parse_hotkey_string(value) for value in shortcuts.values()]
        if not all(bindings) or len(set(bindings)) != len(bindings):
            QMessageBox.warning(self, "Invalid shortcuts", "Choose a valid, distinct shortcut for each action.")
            return

        draft = replace(
            self.config,
            **shortcuts,
            max_edit_distance=self.edit_distance_spin.value(),
            prefix_length=max(self.config.prefix_length, self.edit_distance_spin.value() + 1),
            max_suggestions=self.max_suggestions_spin.value(),
            case_sensitive_preservation=self.case_preservation_cb.isChecked(),
            sentence_correction_enabled=self.sentence_enabled_cb.isChecked(),
            tone_correction_enabled=self.tone_enabled_cb.isChecked(),
            use_gpu_if_available=self.gpu_cb.isChecked(),
            enabled=self.enabled_cb.isChecked(),
            start_with_windows=self.startup_cb.isChecked(),
            tray_notifications=self.notifications_cb.isChecked(),
        )
        startup_before = StartupManager.is_startup_enabled()
        startup_changed = startup_before != draft.start_with_windows
        if startup_changed and not StartupManager.set_startup(draft.start_with_windows):
            QMessageBox.warning(self, "Settings not saved", "Windows startup could not be updated.")
            return
        if not draft.save():
            if startup_changed:
                StartupManager.set_startup(startup_before)
            QMessageBox.warning(self, "Settings not saved", "TypoPilot could not write the settings file.")
            return
        vars(self.config).update(vars(draft))
        self.settings_saved.emit(self.config)
        self.accept()
