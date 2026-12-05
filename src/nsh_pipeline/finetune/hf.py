"""A local Hugging Face model (base + optional LoRA adapter) as an LLM client, so a fresh adapter can be
scored by the real engine on the training machine (tuning) before it is exported to Ollama."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from nsh_pipeline.nl2sql.llm import LLMReply


class HFClient:  # pragma: no cover (needs the ML stack and a model download)
    def __init__(self, base_model: str, adapter_dir=None, max_tokens: int = 512):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model = f"{base_model.split('/')[-1]}{'+' + Path(adapter_dir).parent.name if adapter_dir else ''}"
        self.tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir or base_model))
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="auto")
        if adapter_dir:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter_dir))
        self.net, self.max_tokens, self.adapter_dir = model.eval(), max_tokens, adapter_dir

    def chat(self, messages: list[dict]) -> LLMReply:
        import torch

        start = time.perf_counter()
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        ids = ids.to(self.net.device)
        with torch.no_grad():
            out = self.net.generate(ids, max_new_tokens=self.max_tokens, do_sample=False,
                                    pad_token_id=self.tokenizer.eos_token_id)
        new = out[0][ids.shape[1]:]
        return LLMReply(text=self.tokenizer.decode(new, skip_special_tokens=True), model=self.model,
                        prompt_tokens=int(ids.shape[1]), completion_tokens=int(new.shape[0]),
                        seconds=round(time.perf_counter() - start, 3))

    def digest(self) -> str | None:
        if not self.adapter_dir:
            return None
        config = Path(self.adapter_dir) / "adapter_config.json"
        return "sha256:" + hashlib.sha256(config.read_bytes()).hexdigest()[:16] if config.exists() else None
