"""Temporarily use the Windows clipboard without replacing newer clipboard data."""

from contextlib import contextmanager
import time

import pywintypes
import win32clipboard as clipboard
import win32con
import win32gui
import win32process

_MEMORY_FORMATS = {
    win32con.CF_TEXT, win32con.CF_UNICODETEXT, win32con.CF_OEMTEXT,
    win32con.CF_LOCALE, win32con.CF_DIB, win32con.CF_DIBV5,
}
_REGISTERED_FORMATS = {
    "HTML Format", "Rich Text Format", "PNG", "UniformResourceLocatorW",
    "Chromium internal source URL", "ExcludeClipboardContentFromMonitorProcessing",
    "CanIncludeInClipboardHistory", "CanUploadToCloudClipboard",
}


def sequence_number() -> int:
    return clipboard.GetClipboardSequenceNumber()


@contextmanager
def _open_clipboard(hwnd=0):
    for attempt in range(4):
        try:
            clipboard.OpenClipboard(hwnd)
            break
        except pywintypes.error:
            if attempt == 3:
                raise
            time.sleep(0.015)
    try:
        yield
    finally:
        clipboard.CloseClipboard()


def _snapshot():
    result = {}
    format_id = clipboard.EnumClipboardFormats(0)
    while format_id:
        # Windows synthesizes CF_BITMAP when a device-independent bitmap exists.
        if format_id == win32con.CF_BITMAP and clipboard.IsClipboardFormatAvailable(win32con.CF_DIB):
            format_id = clipboard.EnumClipboardFormats(format_id)
            continue
        if format_id not in _MEMORY_FORMATS and (
            format_id < 0xC000 or clipboard.GetClipboardFormatName(format_id) not in _REGISTERED_FORMATS
        ):
            raise ValueError("The clipboard contains a format TypoPilot cannot restore")
        data = clipboard.GetClipboardData(format_id)
        if not isinstance(data, (str, bytes)):
            raise ValueError("The clipboard contains data TypoPilot cannot restore")
        result[format_id] = data
        format_id = clipboard.EnumClipboardFormats(format_id)
    return result


def _write(formats):
    clipboard.EmptyClipboard()
    for format_id, data in formats.items():
        clipboard.SetClipboardData(format_id, data)


@contextmanager
def temporary_text(text: str):
    # A real owner is required for writing the clipboard after EmptyClipboard.
    hwnd = win32gui.CreateWindowEx(0, "Static", "", 0, 0, 0, 0, 0, win32con.HWND_MESSAGE, 0, 0, None)
    try:
        with _open_clipboard(hwnd):
            backup = _snapshot()
            exclude = clipboard.RegisterClipboardFormat("ExcludeClipboardContentFromMonitorProcessing")
            # CF_UNICODETEXT uses CRLF and ends at the first null.
            if "\0" in text:
                raise ValueError("A clipboard replacement cannot contain a null character")
            text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
            try:
                _write({win32con.CF_UNICODETEXT: text, exclude: b"\1"})
            except Exception:
                _write(backup)
                raise
            owned = [sequence_number()]
        try:
            yield owned
        finally:
            with _open_clipboard(hwnd):
                if sequence_number() == owned[0] or clipboard.GetClipboardOwner() == hwnd:
                    _write(backup)
    finally:
        win32gui.DestroyWindow(hwnd)


def read_text(source_hwnd: int) -> tuple[str | None, int | None]:
    with _open_clipboard():
        owner = clipboard.GetClipboardOwner()
        if not owner or win32process.GetWindowThreadProcessId(owner)[1] != win32process.GetWindowThreadProcessId(source_hwnd)[1]:
            return None, None
        text = (
            clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
            if clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT)
            else None
        )
        return text, sequence_number()
