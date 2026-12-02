"""Unit tests for text detection, casing preservation, and word boundary splitting."""

import ctypes
import pytest
import win32con
import win32gui

from core.text_handler import EditLocation, TextHandler, auto, preserve_capitalization, split_word_and_punctuation


@pytest.mark.parametrize(("text", "caret", "word"), [
    ("recieve", 0, "recieve"),
    ("recieve", 7, "recieve"),
    ("Start 🚀 recieve", 15, "recieve"),
    ("recieve🚀", 8, "recieve"),
])
def test_native_rich_edit_word_and_location_at_document_edges(text, caret, word):
    rich_edit = ctypes.WinDLL("Msftedit.dll")
    hwnd = win32gui.CreateWindowEx(0, "RICHEDIT50W", "", win32con.WS_POPUP | win32con.ES_MULTILINE,
                                   0, 0, 300, 100, 0, 0, 0, None)
    try:
        win32gui.SendMessage(hwnd, win32con.WM_SETTEXT, 0, text)
        native_caret = len(text[:caret].encode("utf-16-le")) // 2
        win32gui.SendMessage(hwnd, win32con.EM_SETSEL, native_caret, native_caret)
        element = auto.ControlFromHandle(hwnd)
        focus = hwnd, tuple(element.GetRuntimeId())
        handler = TextHandler()
        handler._focused_control = lambda: (focus, element)
        found = handler.detect_word_at_cursor()
        assert found is not None and found.raw_word == word
        if caret == len(text):
            target = handler.locate_edit(EditLocation(focus, 0), text)
            assert target is not None and target.text == text
    finally:
        win32gui.DestroyWindow(hwnd)


def test_split_word_and_punctuation():
    # Plain word
    leading, word, trailing = split_word_and_punctuation("recieved")
    assert leading == ""
    assert word == "recieved"
    assert trailing == ""

    # Trailing comma
    leading, word, trailing = split_word_and_punctuation("recieved,")
    assert leading == ""
    assert word == "recieved"
    assert trailing == ","

    # Enclosed in parentheses
    leading, word, trailing = split_word_and_punctuation("(definately)")
    assert leading == "("
    assert word == "definately"
    assert trailing == ")"

    # Word with apostrophe
    leading, word, trailing = split_word_and_punctuation("don't.")
    assert leading == ""
    assert word == "don't"
    assert trailing == "."


def test_preserve_capitalization():
    # Lowercase
    assert preserve_capitalization("recieve", "receive") == "receive"
    assert preserve_capitalization("teh", "the") == "the"

    # Title Case
    assert preserve_capitalization("Recieve", "receive") == "Receive"
    assert preserve_capitalization("Accomodate", "accommodate") == "Accommodate"

    # All Uppercase
    assert preserve_capitalization("RECIEVE", "receive") == "RECEIVE"
    assert preserve_capitalization("DEFINATELY", "definitely") == "DEFINITELY"

    # Mixed or empty
    assert preserve_capitalization("", "word") == "word"
    assert preserve_capitalization("word", "") == ""
