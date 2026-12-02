"""Exercise selected-text corrections with the simulated Windows editor."""

from config import TypoPilotConfig
from pynput.keyboard import Key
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


def test_rewrite_aborts_if_keyboard_input_occurs_during_inference(editor):
    doc, _ = editor
    doc.set_document("He go.", 0, 6)
    manager = make_manager()

    def rewrite_with_intervening_input(text):
        manager.keyboard_manager._on_press(Key.left)
        manager.keyboard_manager._on_release(Key.left)
        return "He goes."

    manager.sentence_corrector.correct_text = rewrite_with_intervening_input
    manager.handle_sentence_correction()
    assert doc.text == "He go."


def test_pause_resume_cancels_remaining_lines_and_the_paste(editor):
    doc, clip = editor
    source = "He go.\r\nHe go again."
    doc.set_document(source, 0, len(source))
    manager = make_manager()
    calls = []

    def pause_then_resume(line):
        calls.append(line)
        for enabled in (False, True):
            manager.config.enabled = enabled
            manager.keyboard_manager.reset_state()
        return "He goes."

    manager.sentence_corrector.correct_text = pause_then_resume
    manager.handle_sentence_correction()
    assert calls == ["He go."]
    assert doc.text == source
    assert clip.sequence == 0


def test_oversized_selection_is_never_partially_replaced(editor):
    doc, clip = editor
    text = "He go. " * 3000
    doc.set_document(text, 0, len(text))
    make_manager().handle_sentence_correction()
    assert doc.text == text
    assert clip.sequence == 0


def test_rewrite_and_undo_in_a_carriage_return_editor(editor):
    doc, _ = editor
    original = "He go.\rNext line."
    doc.set_document(original, 0, len(original))
    manager = make_manager()
    manager.handle_sentence_correction()
    assert doc.text == "He goes.\rNext line."
    manager.handle_undo()
    assert doc.text == original
