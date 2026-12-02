"""In-memory Windows text and clipboard providers used by desktop integration tests."""

from types import SimpleNamespace

import pytest
import win32con
from pynput.keyboard import Key

from core import clipboard
from core import text_handler


def pytest_addoption(parser):
    parser.addoption("--run-neural", action="store_true", help="run tests that require pretrained model weights")


def pytest_configure(config):
    config.addinivalue_line("markers", "neural: requires pretrained model weights")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-neural"):
        for item in items:
            if "neural" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="use --run-neural to exercise pretrained models"))


class MemoryRange:
    def __init__(self, editor, start, end):
        self.editor = editor
        self.start = start
        self.end = end

    def Clone(self):
        return MemoryRange(self.editor, self.start, self.end)

    def Compare(self, other):
        return (self.start, self.end) == (other.start, other.end)

    def MoveEndpointByUnit(self, endpoint, unit, count, waitTime=0):
        old = (self.start, self.end)[endpoint]
        self._set_endpoint(endpoint, max(0, min(old + count, len(self.editor.text))))
        return (self.start, self.end)[endpoint] - old

    def MoveEndpointByRange(self, endpoint, other, other_endpoint, waitTime=0):
        self._set_endpoint(endpoint, (other.start, other.end)[other_endpoint])

    def _set_endpoint(self, endpoint, position):
        if endpoint == 0:
            self.start = position
            self.end = max(position, self.end)
        else:
            self.end = position
            self.start = min(position, self.start)

    def GetText(self, length):
        end = self.end if length == -1 else min(self.end, self.start + length)
        return self.editor.text[self.start:end]

    def GetAttributeValue(self, attr):
        return self.editor.read_only

    def Select(self, waitTime=0):
        self.editor.selection = (self.start, self.end)
        return True

    def FindText(self, needle, backward, ignoreCase):
        start = self.editor.text.rfind(needle, self.start, self.end)
        return None if start == -1 else MemoryRange(self.editor, start, start + len(needle))


class MemoryEditor:
    IsPassword = False
    ClassName = "Edit"
    ControlType = text_handler.auto.ControlType.EditControl

    def __init__(self):
        self.text = ""
        self.selection = (0, 0)
        self.runtime_id = (1,)
        self.has_text_pattern = True
        self.read_only = False

    def GetRuntimeId(self):
        return self.runtime_id

    def GetPattern(self, pattern):
        return self if self.has_text_pattern else None

    def GetSelection(self):
        return [MemoryRange(self, *self.selection)]

    def set_document(self, text, start, end=None):
        self.text = text
        self.selection = (start, start if end is None else end)


class MemoryClipboard:
    def __init__(self):
        self.contents = {win32con.CF_UNICODETEXT: "previous clipboard", 0xC001: b"<b>previous clipboard</b>"}
        self.sequence = 0

    def write(self, formats):
        self.contents = formats
        self.sequence += 1

    def enum_formats(self, previous):
        ids = [0, *self.contents.keys(), 0]
        return ids[ids.index(previous) + 1]


@pytest.fixture
def editor(monkeypatch):
    doc = MemoryEditor()
    clip = MemoryClipboard()
    text_format = win32con.CF_UNICODETEXT

    monkeypatch.setattr(text_handler.auto, "GetFocusedControl", lambda: doc)
    monkeypatch.setattr(text_handler.auto, "GetForegroundWindow", lambda: 10)
    monkeypatch.setattr(text_handler.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(clipboard, "win32gui", SimpleNamespace(CreateWindowEx=lambda *args: 1, DestroyWindow=lambda hwnd: None))
    monkeypatch.setattr(clipboard, "win32process", SimpleNamespace(
        GetWindowThreadProcessId=lambda hwnd: (1, 10 if hwnd == 10 else 99),
    ))
    monkeypatch.setattr(clipboard, "clipboard", SimpleNamespace(
        OpenClipboard=lambda hwnd: None,
        CloseClipboard=lambda: None,
        EnumClipboardFormats=clip.enum_formats,
        GetClipboardFormatName=lambda format_id: "HTML Format",
        IsClipboardFormatAvailable=lambda format_id: format_id in clip.contents,
        GetClipboardData=lambda format_id: clip.contents[format_id],
        GetClipboardOwner=lambda: 10,
        RegisterClipboardFormat=lambda format_name: 0xC002,
        GetClipboardSequenceNumber=lambda: clip.sequence,
        EmptyClipboard=lambda: clip.write({}),
        SetClipboardData=lambda format_id, data: clip.write({**clip.contents, format_id: data}),
    ))

    class Keyboard:
        def __init__(self):
            self.keys = ()

        def pressed(self, *keys):
            from contextlib import contextmanager

            @contextmanager
            def hold():
                self.keys = keys
                try:
                    yield
                finally:
                    self.keys = ()
            return hold()

        def tap(self, key):
            start, end = doc.selection
            if Key.ctrl in self.keys:
                if key == "v" and not doc.read_only:
                    replacement = clip.contents[text_format]
                    if "\r" in doc.text and "\n" not in doc.text:
                        replacement = replacement.replace("\r\n", "\r")
                    doc.set_document(doc.text[:start] + replacement + doc.text[end:], start + len(replacement))
                elif key == "c" and start != end:
                    clip.write({text_format: doc.text[start:end]})
                elif key == Key.left and Key.shift in self.keys:
                    doc.selection = (doc.text.rfind(" ", 0, start) + 1, end)
            elif key == Key.right:
                doc.selection = (end, end)

    monkeypatch.setattr(text_handler, "Controller", Keyboard)
    return doc, clip
