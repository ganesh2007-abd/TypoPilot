
from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

CONFIG_FILE_PATH = Path(__file__).resolve().parent / "config.json"


@dataclass
class TypoPilotConfig:
    enabled: bool = True
    start_with_windows: bool = False
    tray_notifications: bool = True

    word_correction_shortcut: str = "F2"
    word_correction_prev_shortcut: str = "F3"
    sentence_correction_shortcut: str = "F4"
    cancel_shortcut: str = "F7"
    undo_shortcut: str = "F6"

    max_edit_distance: int = 2
    prefix_length: int = 7
    max_suggestions: int = 5
    case_sensitive_preservation: bool = True

    sentence_correction_enabled: bool = True
    sentence_model_name: str = "Unbabel/gec-t5_small"
    use_gpu_if_available: bool = True

    tone_correction_shortcut: str = "F5"
    tone_correction_enabled: bool = True
    tone_model_name: str = "prithivida/informal_to_formal_styletransfer"

    @classmethod
    def load(cls, file_path: Path | str = CONFIG_FILE_PATH) -> TypoPilotConfig:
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
            return cls()

    def save(self, file_path: Path | str = CONFIG_FILE_PATH) -> bool:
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
