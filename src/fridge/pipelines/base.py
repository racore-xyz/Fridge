"""Shared production inference pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fridge.registry import ModelSpec


@dataclass(slots=True)
class GenerationOptions:
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    seed: int = 42


class HFTextGenerationPipeline:
    """Lazy Transformers loader shared by both model-specific pipelines.

    Instantiation is offline and side-effect free. Calling ``load`` or ``generate`` may
    download a pinned checkpoint unless ``local_files_only`` is enabled.
    """

    spec: ModelSpec

    def __init__(
        self,
        *,
        device_map: str = "auto",
        local_files_only: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        self.device_map = device_map
        self.local_files_only = local_files_only
        self.trust_remote_code = trust_remote_code
        self.model: Any | None = None
        self.tokenizer: Any | None = None

    def load(self) -> HFTextGenerationPipeline:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                'Inference dependencies are missing. Run: pip install -e ".[inference]"'
            ) from exc

        dtype = torch.float16 if self.spec.dtype == "float16" else torch.float32
        common = {
            "revision": self.spec.model_revision,
            "local_files_only": self.local_files_only,
            "trust_remote_code": self.trust_remote_code,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec.model_id, **common)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.spec.model_id,
            torch_dtype=dtype,
            device_map=self.device_map,
            low_cpu_mem_usage=True,
            **common,
        )
        self.model.eval()
        return self

    def format_prompt(self, prompt: str, system: str | None = None) -> str:
        if self.tokenizer is None:
            raise RuntimeError("Call load() before format_prompt().")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        template = getattr(self.tokenizer, "chat_template", None)
        if template:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return prompt

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        options: GenerationOptions | None = None,
    ) -> str:
        if self.model is None or self.tokenizer is None:
            self.load()
        assert self.model is not None and self.tokenizer is not None

        import torch

        options = options or GenerationOptions()
        torch.manual_seed(options.seed)
        text = self.format_prompt(prompt, system)
        inputs = self.tokenizer(text, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
        kwargs = {
            "max_new_tokens": options.max_new_tokens,
            "do_sample": options.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if options.do_sample:
            kwargs.update(temperature=options.temperature, top_p=options.top_p)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        continuation = output[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(continuation, skip_special_tokens=True).strip()
