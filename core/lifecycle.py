"""Signal the TypoPilot instance in the current Windows session."""

import sys

import pywintypes
import win32con
import win32event
import winerror

SHUTDOWN_EVENT_NAME = r"Local\TypoPilot_Shutdown"


def request_shutdown() -> bool:
    try:
        event = win32event.OpenEvent(win32con.EVENT_MODIFY_STATE, False, SHUTDOWN_EVENT_NAME)
    except pywintypes.error as error:
        if error.winerror == winerror.ERROR_FILE_NOT_FOUND:
            return False
        raise
    try:
        win32event.SetEvent(event)
    finally:
        event.Close()
    return True


if __name__ == "__main__":
    try:
        message = "TypoPilot shutdown requested." if request_shutdown() else "TypoPilot is not running."
        print(message)
    except pywintypes.error as error:
        print(f"Could not stop TypoPilot: {error}", file=sys.stderr)
        sys.exit(1)
