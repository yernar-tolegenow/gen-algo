"""Story continuation systems.

Stage 1: the two supplied pretrained baselines (tinystories, qwen).
The GRU, the fourth ("chosen") system and the improved variant are added later.

Imports and loaders never train or generate. Everything runs offline on CPU.
"""
import re
import time

from assets import asset_path

# Decoding settings shared by both pretrained baselines (record them in
# experiment_plan.json). Plain text continuation: no chat template.
DECODING = {"do_sample": True, "temperature": 0.8, "top_p": 0.95}
SOFT_DEADLINE_FRACTION = 0.9  # stop a little before the 30 s request timer

_WORD = re.compile(r"\S+")


def cap_words(text, max_words):
    """Cut text after its max_words-th whitespace-delimited word (keeps the original spacing)."""
    matches = list(_WORD.finditer(text))
    if len(matches) <= max_words:
        return text.strip(), False
    return text[: matches[max_words - 1].end()].strip(), True


def load_gru(artifacts_dir):
    raise NotImplementedError("Load your trained CPU GRU")


class HFCausalSystem:
    """A Hugging Face causal LM loaded from a local safetensors directory."""

    def __init__(self, model_dir, system_id):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.system_id = system_id
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=False, local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            trust_remote_code=False,
            use_safetensors=True,
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self.pad_id = next(iter(self.eos_ids)) if self.eos_ids else 0
        self.context = int(getattr(self.model.config, "max_position_embeddings", 2048))

    def _failure(self, status, raw="", tokens=0, attempts=None, error=None):
        return {
            "status": status,
            "continuation": "",
            "raw_output": raw,
            "stop_reason": status,
            "generated_native_tokens": tokens,
            "attempts": attempts or [],
            "error": error,
        }

    def generate(self, prefix, seed, limits):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        start = time.monotonic()
        deadline = start + limits["timeout_seconds"] * SOFT_DEADLINE_FRACTION
        max_words, max_new = limits["max_words"], limits["max_new_tokens"]

        encoded = self.tokenizer(prefix, return_tensors="pt")
        ids = encoded["input_ids"]
        n_prompt = ids.shape[1]
        if n_prompt >= self.context:  # never silently drop part of the opening
            return self._failure(
                "context_overflow",
                error=f"Opening has {n_prompt} tokens; context window is {self.context}",
            )
        max_new = min(max_new, self.context - n_prompt)

        tokenizer, flags = self.tokenizer, {"timeout": False, "words": False}

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                done = False
                if time.monotonic() > deadline:
                    flags["timeout"] = done = True
                else:
                    text = tokenizer.decode(input_ids[0, n_prompt:], skip_special_tokens=True)
                    if len(text.split()) > max_words:  # word max_words is complete
                        flags["words"] = done = True
                return torch.tensor([done] * input_ids.shape[0], dtype=torch.bool)

        torch.manual_seed(seed)
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=ids,
                attention_mask=encoded["attention_mask"],
                max_new_tokens=max_new,
                pad_token_id=self.pad_id,
                stopping_criteria=StoppingCriteriaList([Stop()]),
                **DECODING,
            )
        new_ids = out[0, n_prompt:]
        n_new = int(new_ids.shape[0])
        raw = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        attempt = {
            "candidate": 0,
            "raw_text": raw,
            "generated_native_tokens": n_new,
            "seed": seed,
            "decoding": dict(DECODING),
        }
        if flags["timeout"]:
            return self._failure("timeout", raw, n_new, [attempt], "Soft deadline reached")

        text, truncated = cap_words(raw, max_words)
        if not text:
            return self._failure("error", raw, n_new, [attempt], "Empty continuation")
        if truncated or flags["words"]:
            stop = "word_limit"
        elif n_new and int(new_ids[-1]) in self.eos_ids:
            stop = "eos"
        else:
            stop = "token_limit"
        return {
            "status": "ok",
            "continuation": text,
            "raw_output": raw,
            "stop_reason": stop,
            "generated_native_tokens": n_new,
            "attempts": [attempt],
            "error": None,
        }


def load_system(system_id, variant, artifacts_dir, models_dir):
    if variant == "baseline" and system_id in ("tinystories", "qwen"):
        return HFCausalSystem(str(asset_path(models_dir, system_id)), system_id)
    raise NotImplementedError(f"{system_id}/{variant} is not implemented yet")
