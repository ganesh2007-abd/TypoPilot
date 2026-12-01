"""Exercise selected-text corrections with the simulated Windows editor."""

from config import TypoPilotConfig
from tests.test_correction_manager import make_manager


def test_tone_undo_is_scoped_to_the_original_focused_control(editor):
    doc, _ = editor
    doc.set_document("hey, can you help?", 0, 3)
    manager = make_manager()
    statuses = []
    manager.status_notifier = statuses.append
    manager.rewrite_tone()
    assert doc.text == "Hello, can you help?"

    doc.runtime_id = (2,)
    manager.handle_undo()
    assert doc.text == "Hello, can you help?"
    doc.runtime_id = (1,)
    manager.handle_undo()
    assert doc.text == "hey, can you help?"
    assert statuses == ["TONE REWRITTEN", "UNDO"]


def test_rewrite_aborts_when_selection_changes_during_inference(editor):
    doc, _ = editor
    doc.set_document("He go. Another sentence.", 0, 6)
    manager = make_manager()

    def move_cursor_and_rewrite(text):
        doc.selection = (len(doc.text),) * 2
        return "He goes."

    manager.sentence_corrector.correct_text = move_cursor_and_rewrite
    manager.handle_sentence_correction()
    assert doc.text == "He go. Another sentence."
    assert manager.undo_manager.peek_last() is None


def test_disabled_grammar_and_tone_never_modify_the_selection(editor):
    doc, clip = editor
    doc.has_text_pattern = False
    doc.set_document("He go. hey", 0, 10)
    manager = make_manager(TypoPilotConfig(sentence_correction_enabled=False, tone_correction_enabled=False))
    before = clip.contents
    manager.handle_sentence_correction()
    manager.rewrite_tone()
    assert doc.text == "He go. hey"
    assert clip.contents == before
    assert clip.sequence == 0
