
from types import SimpleNamespace
from unittest.mock import Mock

from core import text_input


def test_unicode_characters_are_delivered_separately_with_surrogate_pairs_together(monkeypatch):
    batches = []

    def send(count, pointer, size):
        batches.append([(pointer[i].data.keyboard.scan_code, pointer[i].data.keyboard.flags) for i in range(count)])
        return count

    sender = Mock(side_effect=send)
    monkeypatch.setattr(text_input.ctypes, "WinDLL", lambda *a, **kw: SimpleNamespace(SendInput=sender))
    pauses = []
    monkeypatch.setattr(text_input.time, "sleep", pauses.append)
    text_input.type_unicode("ab🚀.")
    assert [len(batch) for batch in batches] == [2, 2, 4, 2]
    assert [batch[0][0] for batch in batches] == [ord("a"), ord("b"), 0xD83D, ord(".")]
    assert all([flags for _, flags in batch] == [4, 6] * (len(batch) // 2) for batch in batches)
    assert len(pauses) == 4
