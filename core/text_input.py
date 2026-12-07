
import ctypes
import time
from ctypes import wintypes


class KeyboardInput(ctypes.Structure):
    _fields_ = [
        ("virtual_key", wintypes.WORD), ("scan_code", wintypes.WORD),
        ("flags", wintypes.DWORD), ("time", wintypes.DWORD),
        ("extra_info", ctypes.c_size_t),
    ]


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("x", wintypes.LONG), ("y", wintypes.LONG), ("data", wintypes.DWORD),
        ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra_info", ctypes.c_size_t),
    ]


class InputData(ctypes.Union):
    _fields_ = [("keyboard", KeyboardInput), ("mouse", MouseInput)]


class Input(ctypes.Structure):
    _fields_ = [("kind", wintypes.DWORD), ("data", InputData)]


def type_unicode(text: str) -> None:
    encoded = text.encode("utf-16-le")
    units = [int.from_bytes(encoded[i:i + 2], "little") for i in range(0, len(encoded), 2)]
    events = (Input * (len(units) * 2))()
    for index, unit in enumerate(units):
        events[index * 2] = Input(1, InputData(keyboard=KeyboardInput(0, unit, 0x0004, 0, 0)))
        events[index * 2 + 1] = Input(1, InputData(keyboard=KeyboardInput(0, unit, 0x0006, 0, 0)))
    send_input = ctypes.WinDLL("user32", use_last_error=True).SendInput
    send_input.argtypes = (wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int)
    send_input.restype = wintypes.UINT
    offset = 0
    for character in text:
        count = len(character.encode("utf-16-le"))
        pointer = ctypes.cast(ctypes.byref(events, offset * ctypes.sizeof(Input)), ctypes.POINTER(Input))
        if send_input(count, pointer, ctypes.sizeof(Input)) != count:
            raise OSError(ctypes.get_last_error(), "Windows could not deliver the replacement text")
        offset += count
        time.sleep(0.01)
