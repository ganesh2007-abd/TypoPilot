"""Chronological undo history for edits across all TypoPilot actions."""

from dataclasses import dataclass

from core.text_handler import EditLocation


@dataclass
class EditRecord:
    original: str
    replacement: str
    location: EditLocation | None


class UndoManager:
    def __init__(self, max_history: int = 20):
        self._history: list[EditRecord] = []
        self.max_history = max_history

    def record(self, edit: EditRecord) -> None:
        self._history.append(edit)
        if len(self._history) > self.max_history:
            self._history.pop(0)

    def peek_last(self) -> EditRecord | None:
        return self._history[-1] if self._history else None

    def pop_last(self) -> EditRecord | None:
        return self._history.pop() if self._history else None

    def clear(self) -> None:
        self._history.clear()
