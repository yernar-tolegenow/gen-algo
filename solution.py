"""Story continuation systems.

Systems (system_id):
  gru          - our own small GRU language model
  tinystories  - TinyStories-33M (supplied)
  qwen         - Qwen3-0.6B (supplied)
  chosen       - the fourth model we picked (see model_registry.json)

Variants: "baseline" for all four, and "improved" for the system named in
experiment_plan.json (here: tinystories, which writes several candidates
and keeps the best one).

Imports and loaders never train or generate. Everything runs offline on CPU.
"""
import json
import re
import time
from pathlib import Path

import torch
from torch import nn

from assets import asset_path
from tokenizer import decode, encode

# Decoding settings of the pretrained baselines (copied into experiment_plan.json).
# We continue the opening as plain text: no chat template.
DECODING = {"do_sample": True, "temperature": 0.8, "top_p": 0.95}
SOFT_DEADLINE = 0.9  # stop at 90 % of the time limit, so we can return a clean "timeout"

WORD = re.compile(r"\S+")


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def cap_words(text, max_words):
    """Cut the text after its max_words-th word. Returns (text, was_cut)."""
    words = list(WORD.finditer(text))
    if len(words) <= max_words:
        return text.strip(), False
    return text[: words[max_words - 1].end()].strip(), True


def failure(status, raw="", tokens=0, attempts=None, error=None):
    """The answer we return when generation did not work."""
    return {
        "status": status,
        "continuation": "",
        "raw_output": raw,
        "stop_reason": status,  # for failures the stop reason equals the status
        "generated_native_tokens": tokens,
        "attempts": attempts or [],
        "error": error,
    }


# --------------------------------------------------------------------------
# Our own GRU
# --------------------------------------------------------------------------
class StoryGRU(nn.Module):
    """Embedding -> GRU (one direction) -> linear layer that scores every word."""

    def __init__(self, vocab_size, embedding_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.gru = nn.GRU(
            embedding_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids, hidden=None):
        # input_ids: [batch, length] -> logits: [batch, length, vocab_size]
        x = self.dropout(self.embedding(input_ids))
        x, hidden = self.gru(x, hidden)
        logits = self.output(self.dropout(x))
        return logits, hidden


def build_gru(architecture):
    return StoryGRU(
        architecture["vocab_size"],
        architecture["embedding_size"],
        architecture["hidden_size"],
        architecture["num_layers"],
        architecture["dropout"],
    )


def read_gru_config(artifacts_dir):
    folder = Path(artifacts_dir)
    path = folder / "gru_config.json"
    if not path.exists():  # fall back to the config in the project root
        path = folder.parent / "gru_config.json"
    return json.loads(path.read_text())


def load_gru(artifacts_dir):
    """Load the trained GRU on the CPU, in evaluation mode."""
    config = read_gru_config(artifacts_dir)
    model = build_gru(config["architecture"])
    state = torch.load(Path(artifacts_dir) / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def pick_next_word(logits, temperature, top_p, generator, banned_ids):
    """Sample one word id: temperature first, then keep the top_p most likely words."""
    logits = logits.clone()
    logits[banned_ids] = float("-inf")  # never produce <PAD>, <BOS> or <UNK>
    probs = torch.softmax(logits / temperature, dim=-1)
    sorted_probs, sorted_ids = torch.sort(probs, descending=True)
    before = torch.cumsum(sorted_probs, dim=0) - sorted_probs
    sorted_probs = sorted_probs * (before < top_p)  # the most likely word always stays
    sorted_probs = sorted_probs / sorted_probs.sum()
    choice = torch.multinomial(sorted_probs, 1, generator=generator)
    return int(sorted_ids[choice])


class GRUSystem:
    def __init__(self, artifacts_dir):
        self.model = load_gru(artifacts_dir)
        self.vocab = json.loads((Path(artifacts_dir) / "vocab.json").read_text())
        self.settings = read_gru_config(artifacts_dir)["decoding"]

    def generate(self, prefix, seed, limits):
        special = self.vocab["special_ids"]
        banned = [special["pad"], special["bos"], special["unk"]]
        generator = torch.Generator().manual_seed(seed)

        # Feed <BOS> + the opening, then write one word at a time.
        opening_ids = [special["bos"]] + encode(prefix, self.vocab)
        new_ids, stop = [], "token_limit"
        with torch.inference_mode():
            logits, hidden = self.model(torch.tensor([opening_ids]))
            next_logits = logits[0, -1]
            for _ in range(limits["max_new_tokens"]):
                word_id = pick_next_word(
                    next_logits, self.settings["temperature"], self.settings["top_p"], generator, banned
                )
                new_ids.append(word_id)
                if word_id == special["eos"]:
                    stop = "eos"
                    break
                text = decode([i for i in new_ids], self.vocab)
                if len(text.split()) > limits["max_words"]:
                    stop = "word_limit"
                    break
                logits, hidden = self.model(torch.tensor([[word_id]]), hidden)
                next_logits = logits[0, -1]

        written = [i for i in new_ids if i != special["eos"]]
        raw = decode(written, self.vocab)
        text, was_cut = cap_words(raw, limits["max_words"])
        attempt = {"candidate": 0, "raw_text": raw, "generated_native_tokens": len(new_ids), "seed": seed}
        if not text:
            return failure("error", raw, len(new_ids), [attempt], "Empty continuation")
        return {
            "status": "ok",
            "continuation": text,
            "raw_output": raw,
            "stop_reason": "word_limit" if was_cut else stop,
            "generated_native_tokens": len(new_ids),
            "attempts": [attempt],
            "error": None,
        }


# --------------------------------------------------------------------------
# Hugging Face models (tinystories, qwen, chosen)
# --------------------------------------------------------------------------
class HFSystem:
    """A causal language model stored as safetensors in a local folder."""

    def __init__(self, model_dir):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False, local_files_only=True)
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
        self.pad_id = next(iter(self.eos_ids))
        self.context = int(getattr(self.model.config, "max_position_embeddings", 2048))

    def write(self, prefix, seed, max_new_tokens, max_words, deadline, extra=None):
        """Write ONE continuation. Returns a small dictionary with the raw result."""
        from transformers import StoppingCriteria, StoppingCriteriaList

        encoded = self.tokenizer(prefix, return_tensors="pt")
        n_prompt = encoded["input_ids"].shape[1]
        if n_prompt >= self.context:  # never cut the opening silently
            return {"overflow": True, "n_prompt": n_prompt}
        max_new_tokens = min(max_new_tokens, self.context - n_prompt)

        tokenizer = self.tokenizer
        flags = {"timeout": False, "words": False}

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                done = False
                if time.monotonic() > deadline:
                    flags["timeout"] = done = True
                else:
                    so_far = tokenizer.decode(input_ids[0, n_prompt:], skip_special_tokens=True)
                    if len(so_far.split()) > max_words:
                        flags["words"] = done = True
                return torch.tensor([done] * input_ids.shape[0], dtype=torch.bool)

        torch.manual_seed(seed)
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                max_new_tokens=max_new_tokens,
                pad_token_id=self.pad_id,
                stopping_criteria=StoppingCriteriaList([Stop()]),
                **DECODING,
                **(extra or {}),
            )
        new_ids = out[0, n_prompt:]
        return {
            "overflow": False,
            "text": self.tokenizer.decode(new_ids, skip_special_tokens=True),
            "tokens": int(new_ids.shape[0]),
            "ended_with_eos": bool(len(new_ids)) and int(new_ids[-1]) in self.eos_ids,
            "timeout": flags["timeout"],
            "too_many_words": flags["words"],
        }

    def generate(self, prefix, seed, limits):
        deadline = time.monotonic() + limits["timeout_seconds"] * SOFT_DEADLINE
        result = self.write(prefix, seed, limits["max_new_tokens"], limits["max_words"], deadline)
        if result["overflow"]:
            return failure("context_overflow", error=f"Opening has {result['n_prompt']} tokens, window is {self.context}")

        attempt = {"candidate": 0, "raw_text": result["text"], "generated_native_tokens": result["tokens"], "seed": seed}
        if result["timeout"]:
            return failure("timeout", result["text"], result["tokens"], [attempt], "Soft deadline reached")

        text, was_cut = cap_words(result["text"], limits["max_words"])
        if not text:
            return failure("error", result["text"], result["tokens"], [attempt], "Empty continuation")
        if was_cut or result["too_many_words"]:
            stop = "word_limit"
        elif result["ended_with_eos"]:
            stop = "eos"
        else:
            stop = "token_limit"
        return {
            "status": "ok",
            "continuation": text,
            "raw_output": result["text"],
            "stop_reason": stop,
            "generated_native_tokens": result["tokens"],
            "attempts": [attempt],
            "error": None,
        }


# --------------------------------------------------------------------------
# Improved version: several candidates, keep the best one
# --------------------------------------------------------------------------
NUM_CANDIDATES = 3
EXTRA_SETTINGS = {"no_repeat_ngram_size": 3, "repetition_penalty": 1.1}


def trigrams(words):
    return set(zip(words, words[1:], words[2:]))


def candidate_score(opening, text):
    """Higher is better. Simple rules: do not copy the opening, do not repeat yourself,
    finish the sentence and write enough words."""
    words = [w.strip(".,!?\"';:").lower() for w in text.split()]
    if len(words) < 5:
        return -10.0
    opening_words = [w.strip(".,!?\"';:").lower() for w in opening.split()]
    mine = list(zip(words, words[1:], words[2:]))
    copied = sum(t in trigrams(opening_words) for t in mine) / max(1, len(mine))
    pairs = list(zip(words, words[1:]))
    repeated = 1 - len(set(pairs)) / max(1, len(pairs))
    finished = 1.0 if text.rstrip()[-1] in ".!?\"" else 0.0
    length = min(len(words), 40) / 40
    return -2.0 * copied - 2.0 * repeated + 0.5 * finished + 0.5 * length


def cut_unfinished_sentence(text, min_words=10):
    """Drop a half-written last sentence (if enough text remains)."""
    ends = [m.end() for m in re.finditer(r"[.!?]\"?", text)]
    if ends and ends[-1] < len(text.rstrip()):
        kept = text[: ends[-1]]
        if len(kept.split()) >= min_words:
            return kept
    return text


class CandidateSystem(HFSystem):
    """Improved variant: write NUM_CANDIDATES shorter candidates (they share the
    256-token budget), score them with simple rules and return the best one."""

    def generate(self, prefix, seed, limits):
        deadline = time.monotonic() + limits["timeout_seconds"] * SOFT_DEADLINE
        budget = limits["max_new_tokens"] // NUM_CANDIDATES
        attempts, total_tokens = [], 0
        for number in range(NUM_CANDIDATES):
            result = self.write(prefix, seed * 100 + number, budget, limits["max_words"], deadline, EXTRA_SETTINGS)
            if result["overflow"]:
                return failure("context_overflow", error=f"Opening has {result['n_prompt']} tokens")
            total_tokens += result["tokens"]
            text = cut_unfinished_sentence(cap_words(result["text"], limits["max_words"])[0])
            attempts.append({
                "candidate": number,
                "raw_text": result["text"],
                "text": text,
                "score": candidate_score(prefix, text),
                "generated_native_tokens": result["tokens"],
                "ended_with_eos": result["ended_with_eos"],
                "timeout": result["timeout"],
            })
            if result["timeout"]:
                return failure("timeout", result["text"], total_tokens, attempts, "Soft deadline reached")

        best = max(attempts, key=lambda a: a["score"])
        if not best["text"].strip():
            return failure("error", best["raw_text"], total_tokens, attempts, "Empty continuation")
        return {
            "status": "ok",
            "continuation": best["text"],
            "raw_output": best["raw_text"],
            "stop_reason": "eos" if best["ended_with_eos"] else "token_limit",
            "generated_native_tokens": total_tokens,
            "attempts": attempts,
            "error": None,
        }


# --------------------------------------------------------------------------
# Entry point used by the checker and by run_experiment.py
# --------------------------------------------------------------------------
def load_system(system_id, variant, artifacts_dir, models_dir):
    if system_id == "gru" and variant == "baseline":
        return GRUSystem(artifacts_dir)
    if system_id in ("tinystories", "qwen", "chosen") and variant == "baseline":
        return HFSystem(str(asset_path(models_dir, system_id)))
    if system_id == "tinystories" and variant == "improved":
        return CandidateSystem(str(asset_path(models_dir, "tinystories")))
    raise ValueError(f"Unknown system: {system_id}/{variant}")
