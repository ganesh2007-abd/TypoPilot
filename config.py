"""Configuration manager for TypoPilot.

Handles persistent application settings, keyboard shortcuts, and NLP engine parameters.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

# Default path for persistent settings
CONFIG_FILE_PATH = Path(__file__).resolve().parent / "config.json"


@dataclass
class TypoPilotConfig:
    # General
    enabled: bool = True
    start_with_windows: bool = False
    tray_notifications: bool = True

    # Keyboard Shortcuts (human-readable string format)
    word_correction_shortcut: str = "F2"            # Next candidate / Activate
    word_correction_prev_shortcut: str = "Shift+F2" # Previous candidate
    sentence_correction_shortcut: str = "Ctrl+F2"  # Sentence correction
    cancel_shortcut: str = "Esc"                   # Restore original misspelled text
    undo_shortcut: str = "Ctrl+Alt+Z"

    # NLP Word Correction Settings
    max_edit_distance: int = 2
    prefix_length: int = 7
    max_suggestions: int = 5
    case_sensitive_preservation: bool = True

    # NLP Sentence Correction Settings
    sentence_correction_enabled: bool = True
    sentence_model_name: str = "Unbabel/gec-t5_small"
    use_gpu_if_available: bool = True

    # NLP Professional Tone & Style Transfer Settings
    tone_correction_shortcut: str = "Ctrl+Alt+F5"
    tone_correction_enabled: bool = True
    tone_model_name: str = "prithivida/informal_to_formal_styletransfer"

    @classmethod
    def load(cls, file_path: Path | str = CONFIG_FILE_PATH) -> TypoPilotConfig:
        """Loads configuration from JSON file, falling back to defaults if missing or corrupted."""
        path = Path(file_path)
        if not path.exists():
            config = cls()
            config.save(path)
            return config

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return cls()
            # Retain custom shortcuts from settings saved before the tone field was added.
            legacy_tone = data.get("tone_trigger_key")
            if isinstance(legacy_tone, str) and legacy_tone.strip().lower() not in ("", "f5"):
                data.setdefault("tone_correction_shortcut", legacy_tone)
            defaults = asdict(cls())
            values = {
                name: value
                for name, default in defaults.items()
                if type(value := data.get(name)) is type(default) and value != ""
            }
            bounds = {"max_edit_distance": (1, 3), "prefix_length": (2, 12), "max_suggestions": (1, 10)}
            for name, (minimum, maximum) in bounds.items():
                if not minimum <= values.get(name, defaults[name]) <= maximum:
                    values.pop(name, None)
            if values.get("prefix_length", defaults["prefix_length"]) <= values.get(
                "max_edit_distance", defaults["max_edit_distance"],
            ):
                values.pop("prefix_length", None)
            return cls(**values)
        except (OSError, ValueError):
            # If corrupted, return default without crashing
            return cls()

    def save(self, file_path: Path | str = CONFIG_FILE_PATH) -> bool:
        """Saves current configuration to JSON file."""
        path = Path(file_path)
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False,
            ) as f:
                temporary = Path(f.name)
                json.dump(asdict(self), f, indent=4)
                f.write("\n")
            temporary.replace(path)
            return True
        except (OSError, TypeError, ValueError) as e:
            print(f"[TypoPilot] Error saving configuration: {e}")
            return False
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
