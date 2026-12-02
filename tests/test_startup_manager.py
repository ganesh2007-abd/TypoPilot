"""Unit tests for Windows startup integration."""

from uuid import uuid4

import win32event
from win32com.client import Dispatch

from core import lifecycle
from core.startup_manager import StartupManager


def test_startup_launcher_path():
    executable, script = StartupManager.get_launcher()
    assert executable.is_file()
    assert script.name == "main.py"


def test_startup_toggle(tmp_path, monkeypatch):
    monkeypatch.setattr(StartupManager, "get_startup_folder", staticmethod(lambda: tmp_path))

    assert StartupManager.is_startup_enabled() is False
    legacy = tmp_path / "TypoPilot.bat"
    legacy.write_text("@echo off\n")
    assert StartupManager.is_startup_enabled() is True

    # Toggle to True
    res = StartupManager.set_startup(True)
    assert res is True
    assert StartupManager.is_startup_enabled() is True
    path = tmp_path / "TypoPilot.lnk"
    assert path.is_file()
    assert not legacy.exists()
    shortcut = Dispatch("WScript.Shell").CreateShortcut(str(path))
    executable, script = StartupManager.get_launcher()
    assert shortcut.TargetPath.lower() == str(executable).lower()
    assert shortcut.Arguments == f'"{script}"'

    # Toggle to False
    res = StartupManager.set_startup(False)
    assert res is True
    assert StartupManager.is_startup_enabled() is False
    assert not path.exists()


def test_shutdown_signals_only_the_named_instance(monkeypatch):
    name = rf"Local\TypoPilot_Test_{uuid4().hex}"
    monkeypatch.setattr(lifecycle, "SHUTDOWN_EVENT_NAME", name)
    assert not lifecycle.request_shutdown()
    event = win32event.CreateEvent(None, True, False, name)
    unrelated = win32event.CreateEvent(None, True, False, None)
    try:
        assert lifecycle.request_shutdown()
        assert win32event.WaitForSingleObject(event, 0) == win32event.WAIT_OBJECT_0
        assert win32event.WaitForSingleObject(unrelated, 0) == win32event.WAIT_TIMEOUT
    finally:
        event.Close()
        unrelated.Close()
