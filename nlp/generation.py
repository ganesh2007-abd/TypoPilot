"""Bound local model inference and reject partial replacements."""

import threading


class PretrainedTextModel:
    """Load and warm one model for both asynchronous and synchronous callers."""

    def __init__(self, model_name: str, use_gpu: bool, warmup_prompt: str):
        self.model_name = model_name
        self.use_gpu = use_gpu
        self._warmup_prompt = warmup_prompt
        self.device = "cpu"
        self._model = self._tokenizer = None
        self._is_quantized = False
        self._loading_thread = None
        self._state_lock = threading.Lock()

    def is_available(self) -> bool:
        try:
            import torch
            import transformers
            return True
        except (ImportError, OSError):
            return False

    def is_ready(self) -> bool:
        with self._state_lock:
            return self._model is not None

    def _start_loading(self):
        with self._state_lock:
            if self._model is not None:
                return None
            if self._loading_thread is None or not self._loading_thread.is_alive():
                self._loading_thread = threading.Thread(
                    target=self._load_worker, name=f"TypoPilot-{self.model_name}", daemon=True,
                )
                self._loading_thread.start()
            return self._loading_thread

    def preload_async(self) -> None:
        self._start_loading()

    def load_model(self) -> bool:
        worker = self._start_loading()
        if worker is not None:
            worker.join()
        return self.is_ready()

    @staticmethod
    def _from_pretrained(factory, name, **options):
        try:
            return factory.from_pretrained(name, local_files_only=True, **options)
        except OSError:
            return factory.from_pretrained(name, **options)

    def _load_and_warm(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tokenizer = self._from_pretrained(AutoTokenizer, self.model_name)

        def warm(model, device):
            inputs = tokenizer(self._warmup_prompt, return_tensors="pt").to(device)
            with torch.inference_mode():
                model.eval().generate(**inputs, max_length=16, num_beams=1)

        if self.use_gpu and torch.cuda.is_available():
            try:
                model = self._from_pretrained(AutoModelForSeq2SeqLM, self.model_name, torch_dtype=torch.float16)
                model = model.to("cuda")
                warm(model, "cuda")
                return model, tokenizer, "cuda", False
            except RuntimeError as error:
                print(f"[TypoPilot] CUDA unavailable for {self.model_name}, using CPU: {error}")
                model = None

        base_model = self._from_pretrained(AutoModelForSeq2SeqLM, self.model_name, low_cpu_mem_usage=True)
        model, quantized = quantize_cpu_model(base_model)
        try:
            warm(model, "cpu")
        except RuntimeError:
            if not quantized:
                raise
            model, quantized = base_model, False
            warm(model, "cpu")
        return model, tokenizer, "cpu", quantized

    def _load_worker(self):
        try:
            model, tokenizer, device, quantized = self._load_and_warm()
        except Exception as error:
            print(f"[TypoPilot] Could not prepare {self.model_name}: {error}")
            return
        with self._state_lock:
            self._model, self._tokenizer = model, tokenizer
            self.device, self._is_quantized = device, quantized


def quantize_cpu_model(model):
    import torch

    quantization = getattr(getattr(torch, "ao", None), "quantization", None)
    dynamic = getattr(quantization, "quantize_dynamic", None)
    if dynamic is not None:
        try:
            return dynamic(model, {torch.nn.Linear}, dtype=torch.qint8), True
        except (RuntimeError, NotImplementedError) as error:
            print(f"[TypoPilot] CPU INT8 quantization unavailable: {error}")
    return model, False


def generate_complete(model, tokenizer, prompt: str, device: str, max_output: int) -> str | None:
    import torch

    input_limit = min(256, tokenizer.model_max_length)
    # Keep one extra token so an oversized input can be rejected before generation.
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=input_limit + 1)
    if inputs.input_ids.shape[-1] > input_limit:
        return None
    with torch.inference_mode():
        sequence = model.generate(
            **inputs.to(device),
            max_new_tokens=max_output,
            num_beams=1,
            do_sample=False,
            forced_eos_token_id=None,
            return_dict_in_generate=False,
        )[0]
    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = (eos_ids,)
    if not eos_ids or len(sequence) < 2 or sequence[-1].item() not in eos_ids:
        return None
    return tokenizer.decode(sequence, skip_special_tokens=True).strip() or None
