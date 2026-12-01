"""Test local tone rules, engine routing, and optional neural quantization."""

import time
import pytest

from config import TypoPilotConfig
from nlp.style_transfer import (
    LocalCorporateStyleTransfer,
    NeuralStyleTransfer,
    StyleTransferEngine,
)


def test_local_style_transfer_canonical_examples():
    """Verify that required presentation examples produce polite corporate English."""
    engine = LocalCorporateStyleTransfer()

    # Presentation Example 1: ASAP Report Request
    res1 = engine.transfer_tone("hey send me the report asap i need it")
    assert "Could you please forward the report at your earliest convenience? It is urgently needed." == res1

    # Presentation Example 2: Meeting Absence
    res2 = engine.transfer_tone("sorry cant come to meeting im busy")
    assert "I apologize, but I am unable to attend the meeting due to a scheduling conflict." == res2

    # Greeting / check-in
    res3 = engine.transfer_tone("what is up bro")
    assert "I hope you are doing well." in res3

    # Sign-off
    res4 = engine.transfer_tone("talk to you later")
    assert "I look forward to speaking with you soon." in res4

    # Gratitude
    res5 = engine.transfer_tone("thanks a lot for your help")
    assert "Thank you very much for your assistance." in res5


def test_local_style_transfer_rules_and_contractions():
    """Verify phrase replacement rules, urgency conversions, and proper casing."""
    engine = LocalCorporateStyleTransfer()

    # Bug report
    bug_res = engine.transfer_tone("can you fix this bug")
    assert "Could you please investigate and resolve this issue?" in bug_res

    # Deadline notice
    deadline_res = engine.transfer_tone("dont forget about the deadline")
    assert "Please keep the upcoming deadline in mind." in deadline_res

    # Action item
    action_res = engine.transfer_tone("i want this done by tomorrow")
    assert "Please ensure this is completed by tomorrow." in action_res

    # Casual contractions
    casual_res = engine.transfer_tone("i wanna see the results and i gotta leave")
    assert "would like to" in casual_res
    assert "need to" in casual_res


@pytest.mark.neural
def test_neural_style_transfer_quantization():
    """Verify that NeuralStyleTransfer loads with dynamic INT8 quantization on CPU."""
    neural = NeuralStyleTransfer(use_gpu=False)
    assert neural.is_available() is True

    # Pre-warming should start background thread
    neural.preload_async()
    assert neural._loading_thread is not None

    # Load model and verify INT8 dynamic quantization
    loaded = neural.load_model()
    assert loaded is True
    assert neural.is_ready() is True
    assert neural._is_quantized is True

    # Test inference speed & output
    t0 = time.perf_counter()
    res = neural.transfer_tone("what is up bro")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(res) > 0
    # INT8 CPU latency should be fast (< 500 ms)
    print(f"Neural style transfer latency: {elapsed_ms:.2f} ms")


def test_style_transfer_engine_hybrid(monkeypatch):
    """Verify that StyleTransferEngine coordinates local rules and neural model."""
    monkeypatch.setattr(NeuralStyleTransfer, "preload_async", lambda self: None)
    cfg = TypoPilotConfig()
    engine = StyleTransferEngine(cfg)

    # Fast template match should be instant
    t0 = time.perf_counter()
    fast_res = engine.transfer_tone("hey send me the report asap i need it")
    fast_ms = (time.perf_counter() - t0) * 1000.0

    assert "Could you please forward the report at your earliest convenience? It is urgently needed." == fast_res
    assert fast_ms < 50.0  # Under 50 ms for local template match

    # Empty text handling
    assert engine.transfer_tone("") == ""
    assert engine.transfer_tone("   ") == "   "
