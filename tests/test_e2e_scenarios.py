"""Regression tests for local grammar and clipboard-based text interaction."""

from config import TypoPilotConfig
from core import clipboard
from nlp.sentence_corrector import SentenceCorrector
from nlp.spell_checker import SpellChecker
from tests.test_correction_manager import make_manager


def test_clipboard_restored_after_rewrite_and_no_op(editor):
    doc, clip = editor
    doc.has_text_pattern = False
    doc.set_document("He go.", 0, 6)
    before = clip.contents.copy()
    manager = make_manager()
    manager.handle_sentence_correction()
    assert doc.text == "He goes."
    assert clip.contents == before
    doc.selection = (0, len(doc.text))
    manager.handle_sentence_correction()
    assert doc.text == "He goes."
    assert clip.contents == before


def test_clipboard_restored_after_engine_error(editor):
    doc, clip = editor
    doc.has_text_pattern = False
    doc.set_document("He go.", 0, 6)
    before = clip.contents.copy()
    manager = make_manager()

    def fail(text):
        raise RuntimeError("model failed")

    manager.sentence_corrector.correct_text = fail
    manager.handle_sentence_correction()
    assert doc.text == "He go."
    assert clip.contents == before


def test_newer_clipboard_copy_is_left_in_place(editor):
    _, clip = editor
    with clipboard.temporary_text("temporary"):
        clip.write({13: "new copy"})
    assert clip.contents == {13: "new copy"}


def test_word_fallback_does_not_use_stale_clipboard_when_copy_fails(editor):
    doc, clip = editor
    doc.has_text_pattern = False
    doc.set_document("recieve", 0)
    before = clip.contents.copy()
    make_manager().handle_next_prediction()
    assert doc.text == "recieve"
    assert clip.contents == before


def test_word_fallback_corrects_verified_selection_but_never_blindly_undos(editor):
    doc, clip = editor
    doc.has_text_pattern = False
    doc.set_document("Please recieve, please.", len("Please recieve,"))
    before = clip.contents.copy()
    manager = make_manager()
    manager.handle_next_prediction()
    assert doc.text == "Please receive, please."
    assert clip.contents == before
    manager.handle_undo()
    assert doc.text == "Please receive, please."


def test_fallback_word_action_preserves_existing_selection(editor):
    doc, _ = editor
    doc.has_text_pattern = False
    doc.set_document("Keep this selected", 5, 18)
    make_manager().handle_next_prediction()
    assert doc.selection == (5, 18)


def test_fallback_edit_does_not_block_undo_in_another_editor(editor):
    doc, _ = editor
    manager = make_manager()
    doc.set_document("recieve", 7)
    manager.handle_next_prediction()
    doc.has_text_pattern = False
    doc.runtime_id = (2,)
    doc.set_document("He go.", 0, 6)
    manager.handle_sentence_correction()
    assert doc.text == "He goes."
    doc.has_text_pattern = True
    doc.runtime_id = (1,)
    doc.set_document("receive", 7)
    manager.handle_undo()
    assert doc.text == "recieve"


def test_sentence_and_paragraph_corrections():
    """Scenario: User highlights sentence or multi-line paragraph and triggers Ctrl+F2."""
    cfg = TypoPilotConfig(sentence_correction_enabled=False)
    checker = SpellChecker(cfg)
    corrector = SentenceCorrector(cfg, checker)

    # Single sentence test cases
    assert "He goes to college every day." in corrector.correct_text("He go to college every day.")
    assert "She doesn't like mathematics." in corrector.correct_text("She don't like mathematics.")
    assert "They were playing football." in corrector.correct_text("They was playing football.")
    assert "I have completed my assignment." in corrector.correct_text("I has completed my assignment.")

    # Multi-line paragraph correction
    paragraph = (
        "He go to college everyday and attend classes regularly.\n"
        "She don't like mathematics but they was studying hard."
    )
    corrected_p = corrector.correct_text(paragraph)
    assert "He goes to college every day and attends classes regularly." in corrected_p
    assert "She doesn't like mathematics" in corrected_p
    assert "they were studying hard" in corrected_p
