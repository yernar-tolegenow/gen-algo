"""Fill in the records that need your computer / the internet:
   - model_registry.json : the fourth model (revision and size are read from Hugging Face)
   - environment.json    : hardware and library versions

    python fill_records.py
"""
import json
import os
import platform
from importlib.metadata import version

from huggingface_hub import HfApi

CHOSEN = "HuggingFaceTB/SmolLM2-135M"
PACKAGES = ["torch", "numpy", "transformers", "tokenizers", "safetensors", "huggingface-hub"]
versions = {name: version(name) for name in PACKAGES}


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def ram_gib():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    return None


registry = json.load(open("model_registry.json"))
info = HfApi().model_info(CHOSEN)
registry["chosen"] = {
    "origin": "pretrained",
    "repo_id": CHOSEN,
    "revision": info.sha,
    "parameter_count": int(info.safetensors.total),
    "tokenizer": CHOSEN,
    "dependencies": versions,
}
for name in ["tinystories", "qwen"]:
    registry[name]["dependencies"] = versions
json.dump(registry, open("model_registry.json", "w"), indent=2)
print("chosen model:", CHOSEN, info.sha, registry["chosen"]["parameter_count"], "parameters")

environment = {
    "hardware": {"cpu": cpu_name(), "logical_cores": os.cpu_count(), "ram_gib": ram_gib(), "gpu": None},
    "python": platform.python_version(),
    "packages": versions,
    "training_resources": {"device": "CPU only", "threads": min(4, os.cpu_count())},
    "inference_resources": {"device": "CPU only"},
    "cpu_threads": 4,
}
json.dump(environment, open("environment.json", "w"), indent=2)
print("environment.json written")
