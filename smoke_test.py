"""Quick local check of one system: python smoke_test.py tinystories MODEL_CACHE"""
import json
import sys
import time

from solution import load_system

system_id, models_dir = sys.argv[1], sys.argv[2]
limits = {"max_words": 80, "max_new_tokens": 256, "timeout_seconds": 30}
prompts = [json.loads(x) for x in open("data/development_prompts.jsonl")]

t = time.perf_counter()
system = load_system(system_id, "baseline", "artifacts", models_dir)
print(f"load: {time.perf_counter() - t:.1f}s")

for p in prompts[:3]:
    t = time.perf_counter()
    r = system.generate(p["prefix"], 17, limits)
    print(f"\n[{p['id']}] {time.perf_counter() - t:.1f}s status={r['status']} stop={r['stop_reason']} tokens={r['generated_native_tokens']}")
    print("OPENING:     ", p["prefix"])
    print("CONTINUATION:", r["continuation"], f"({len(r['continuation'].split())} words)")

a = system.generate(prompts[0]["prefix"], 17, limits)
b = system.generate(prompts[0]["prefix"], 17, limits)
print("\nsame seed -> same text:", a["continuation"] == b["continuation"])
