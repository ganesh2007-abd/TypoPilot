"""Regression tests for corrections that change document text."""

import re
from types import SimpleNamespace

from config import TypoPilotConfig
from core.correction_manager import CorrectionManager
from core.keyboard_manager import KeyboardManager


def make_manager(config=None):
    cfg = config or TypoPilotConfig()
    checker = SimpleNamespace(
        is_correct=lambda word: word.lower() != "recieve",
        get_suggestions=lambda *args, **kwargs: ["receive", "received"],
    )
    sentence = SimpleNamespace(correct_text=lambda text: re.sub(r"\bHe go\b", "He goes", text))
    tone = SimpleNamespace(transfer_tone=lambda text: text.replace("hey", "Hello"))
    return CorrectionManager(
        cfg, KeyboardManager(cfg), spell_checker=checker, sentence_corrector=sentence, style_transfer=tone,
    )


def test_corrects_whole_word_from_inside_and_keeps_surrounding_text(editor):
    doc, _ = editor
    doc.set_document("I (Recieve), please.", len("I (Rec"))
    manager = make_manager()
    manager.handle_next_prediction()
    assert doc.text == "I (Receive), please."


def test_cycle_back_and_cancel_restore_the_exact_original(editor):
    doc, _ = editor
    doc.set_document("Please recieve,  ", len("Please recieve,  "))
    manager = make_manager()
    manager.handle_next_prediction()
    manager.handle_next_prediction()
    assert doc.text == "Please received,  "
    manager.handle_prev_prediction()
    assert doc.text == "Please receive,  "
    manager.handle_cancel_restore()
    assert doc.text == "Please recieve,  "
    assert manager.undo_manager.peek_last() is None


def test_same_candidate_at_another_location_cannot_be_replaced_or_undone(editor):
    doc, _ = editor
    doc.set_document("recieve receive", len("recieve"))
    manager = make_manager()
    manager.handle_next_prediction()
    doc.selection = (len(doc.text),) * 2
    manager.handle_prev_prediction()
    manager.handle_undo()
    assert doc.text == "receive receive"
    doc.selection = (len("receive"),) * 2
    manager.handle_undo()
    assert doc.text == "recieve receive"


def test_cycling_without_a_text_range_does_not_edit_the_document(editor):
    doc, _ = editor
    doc.set_document("recieve", len("recieve"))
    manager = make_manager()
    manager.handle_next_prediction()
    doc.IsPassword = True
    manager.handle_prev_prediction()
    manager.handle_cancel_restore()
    assert doc.text == "receive"


def test_undo_uses_chronological_order_and_replaces_instead_of_inserting(editor):
    doc, _ = editor
    doc.set_document("He go. I recieve.", 0, len("He go."))
    manager = make_manager()
    manager.handle_sentence_correction()
    doc.selection = (doc.text.index(".", 8),) * 2
    manager.handle_next_prediction()
    assert doc.text == "He goes. I receive."
    manager.handle_undo()
    assert doc.text == "He goes. I recieve."
    doc.selection = (len("He goes."),) * 2
    manager.handle_undo()
    assert doc.text == "He go. I recieve."


def test_word_undo_uses_current_candidate_with_punctuation_and_spacing(editor):
    doc, _ = editor
    doc.set_document('RECIEVE, ', len('RECIEVE, '))
    manager = make_manager()
    manager.handle_next_prediction()
    manager.handle_next_prediction()
    assert doc.text == "RECEIVED, "
    manager.handle_undo()
    assert doc.text == "RECIEVE, "


def test_disabling_case_preservation_applies_the_dictionary_casing(editor):
    doc, _ = editor
    doc.set_document("RECIEVE", len("RECIEVE"))
    manager = make_manager(TypoPilotConfig(case_sensitive_preservation=False))
    manager.handle_next_prediction()
    assert doc.text == "receive"
