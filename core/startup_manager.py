"""Windows startup integration manager for TypoPilot.

Manages automatic startup on Windows boot via user Startup folder.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from win32com.client import Dispatch

APP_NAME = "TypoPilot"


class StartupManager:
    """Manages Windows boot startup configuration without requiring administrator privileges."""

    @staticmethod
    def get_launcher() -> tuple[Path, Path]:
        """Return the windowless interpreter and entry point as separate paths."""
        base_dir = Path(__file__).resolve().parent.parent
        venv_pythonw = base_dir / ".venv" / "Scripts" / "pythonw.exe"
        main_script = base_dir / "main.py"

        if venv_pythonw.is_file():
            return venv_pythonw, main_script
        executable = Path(sys.executable)
        windowless = executable.with_name("pythonw.exe")
        return (windowless if windowless.is_file() else executable), main_script

    @staticmethod
    def get_startup_folder() -> Path:
        """Returns the user's personal Windows Startup directory."""
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
        return Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"

    @classmethod
    def get_startup_shortcut_path(cls) -> Path:
        return cls.get_startup_folder() / f"{APP_NAME}.lnk"

    @classmethod
    def is_startup_enabled(cls) -> bool:
        """Checks if TypoPilot is currently configured to start with Windows."""
        try:
            path = cls.get_startup_shortcut_path()
            return path.is_file() or path.with_suffix(".bat").is_file()
        except Exception:
            return False

    @classmethod
    def set_startup(cls, enabled: bool) -> bool:
        """Enables or disables automatic startup with Windows by managing user's startup folder."""
        try:
            path = cls.get_startup_shortcut_path()
            legacy = path.with_suffix(".bat")
            if enabled:
                path.parent.mkdir(parents=True, exist_ok=True)
                executable, script = cls.get_launcher()
                link = Dispatch("WScript.Shell").CreateShortcut(str(path))
                link.TargetPath = str(executable)
                link.Arguments = f'"{script}"'
                link.WorkingDirectory = str(script.parent)
                link.Save()
            else:
                path.unlink(missing_ok=True)
            legacy.unlink(missing_ok=True)
            return True
        except Exception as e:
            print(f"[TypoPilot Startup] Error modifying startup file: {e}")
            return False
