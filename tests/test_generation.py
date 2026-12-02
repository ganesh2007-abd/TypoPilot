"""Ensure a clipped model result cannot become an edit."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from nlp.generation import PretrainedTextModel, generate_complete
from nlp import generation


def test_concurrent_preload_and_blocking_call_share_one_warmup(monkeypatch):
    engine = PretrainedTextModel("test", False, "hello")
    started, release = Event(), Event()
    attempts = []

    def load():
        attempts.append(True)
        started.set()
        assert release.wait(5)
        return object(), object(), "cpu", False

    monkeypatch.setattr(engine, "_load_and_warm", load)
    engine.preload_async()
    assert started.wait(5)
    with ThreadPoolExecutor(max_workers=4) as pool:
        waiting = [pool.submit(engine.load_model) for _ in range(4)]
        engine.preload_async()
        assert not engine.is_ready()
        release.set()
        assert all(task.result(timeout=5) for task in waiting)
    assert len(attempts) == 1


def test_failed_warmup_leaves_model_unpublished_and_can_retry(monkeypatch):
    engine = PretrainedTextModel("test", False, "hello")

    def fail():
        raise RuntimeError("model could not generate")

    monkeypatch.setattr(engine, "_load_and_warm", fail)
    assert not engine.load_model()
    assert not engine.is_ready()
    monkeypatch.setattr(engine, "_load_and_warm", lambda: (object(), object(), "cpu", False))
    assert engine.load_model()


def test_cuda_and_int8_warmup_failures_fall_back_to_working_cpu_weights(monkeypatch):
    attempts = []

    class Model:
        def __init__(self, mode="fp32"):
            self.mode = mode

        def to(self, device):
            self.mode = device
            return self

        def eval(self):
            return self

        def generate(self, **options):
            attempts.append(self.mode)
            if self.mode != "fp32":
                raise RuntimeError("kernel unavailable")

    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True), float16="fp16",
                            inference_mode=nullcontext)
    tokenizer = lambda *a, **kw: SimpleNamespace(to=lambda device: {})
    factories = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer),
        AutoModelForSeq2SeqLM=SimpleNamespace(from_pretrained=lambda *a, **kw: Model()),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", factories)
    monkeypatch.setattr(generation, "quantize_cpu_model", lambda base: (Model("int8"), True))
    engine = PretrainedTextModel("test", True, "hello")
    assert engine.load_model()
    assert engine.device == "cpu"
    assert not engine._is_quantized
    assert attempts == ["cuda", "int8", "fp32"]


def test_rejects_oversized_input_and_incomplete_output(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))

    class Inputs(dict):
        def __init__(self, length):
            super().__init__(input_ids=SimpleNamespace(shape=(1, length)))
            self.input_ids = self["input_ids"]

        def to(self, device):
            return self

    class Tokenizer:
        model_max_length = 256
        length = 257

        def __call__(self, *args, **kwargs):
            return Inputs(self.length)

        def decode(self, sequence, skip_special_tokens):
            return "Complete."

    class Model:
        generation_config = SimpleNamespace(eos_token_id=1)
        end = 9
        calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            return [[SimpleNamespace(item=lambda token=token: token) for token in (0, 9, self.end)]]

    tokenizer, model = Tokenizer(), Model()
    assert generate_complete(model, tokenizer, "text", "cpu", 32) is None
    assert model.calls == 0
    tokenizer.length = 16
    assert generate_complete(model, tokenizer, "text", "cpu", 32) is None
    model.end = 1
    assert generate_complete(model, tokenizer, "text", "cpu", 32) == "Complete."
