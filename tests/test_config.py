"""Unit tests for configuration manager."""

import tempfile
import json
from pathlib import Path
from config import TypoPilotConfig


def test_invalid_settings_fall_back_per_field(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "enabled": False, "max_edit_distance": 3, "prefix_length": 2,
        "max_suggestions": "many", "tone_correction_shortcut": [],
    }))
    cfg = TypoPilotConfig.load(path)
    assert not cfg.enabled
    assert cfg.max_edit_distance == 3
    assert cfg.prefix_length == 7
    assert cfg.max_suggestions == 5
    assert cfg.tone_correction_shortcut == "Ctrl+Alt+F5"


def test_failed_save_leaves_previous_config_in_place(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    cfg = TypoPilotConfig()
    assert cfg.save(path)

    def fail_replace(*args):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "replace", fail_replace)
    cfg.enabled = False
    assert not cfg.save(path)
    assert TypoPilotConfig.load(path).enabled
    assert list(tmp_path.iterdir()) == [path]


def test_default_config():
    cfg = TypoPilotConfig()
    assert cfg.enabled is True
    assert cfg.word_correction_shortcut == "F2"
    assert cfg.sentence_correction_shortcut == "Ctrl+F2"
    assert cfg.cancel_shortcut == "Esc"
    assert cfg.max_edit_distance == 2
    assert cfg.max_suggestions == 5


def test_config_save_and_load():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "test_config.json"

        # Create custom config
        cfg = TypoPilotConfig(
            enabled=False,
            word_correction_shortcut="F3",
            max_edit_distance=1,
            max_suggestions=8,
        )
        assert cfg.save(config_path) is True

        # Load back
        loaded = TypoPilotConfig.load(config_path)
        assert loaded.enabled is False
        assert loaded.word_correction_shortcut == "F3"
        assert loaded.max_edit_distance == 1
        assert loaded.max_suggestions == 8
