# Getting started

This is interface revision **r4**, runtime patch **2026-12-04-r4.2**. Read `assignment.md` (including **Resource limits**) and `specification.md` first. Implement `solution.py`, `train.py` and `evaluator_solution.py`; record your actual choices in the configuration files. The course supplies TinyStories data, vocabulary, fixed model identities, a safe export of the TinyStories pretrained tensors, measurement tools and the full checker.

Use Python 3.11 and a CPU-compatible PyTorch environment. `requirements.txt` lists the published runtime. On Linux, the hosted runner installs pinned libraries from organizer-provided wheels. On your computer, install the corresponding packages in a virtual environment. A CPU build of `llama-cpp-python` is needed to run the Prometheus baseline locally; its official CPU wheel index is `https://abetlen.github.io/llama-cpp-python/whl/cpu`. The course worker itself needs no student installation commands.

Implement the interfaces, train, run the comparison and generate the required results using the commands in `specification.md`. `assets.asset_path(models_dir, name)` resolves course-prepared assets. For a fourth model, declare released weights or your own trained checkpoint. Rules need no evaluator weights; learned evaluators declare their assets in the evaluator profile.

Run the full check:

```sh
python check_submission.py --submission-dir . --model-cache MODEL_CACHE
```

The first run may download several gigabytes of pinned public weights. Downloads and package preparation are separate from measured model inference. `--model-cache` preserves your local model download cache. Once all required weights are cached, add `--offline`. The full CPU check can take many minutes because it runs the generators and both evaluators sequentially.

For quick delivery/record debugging only:

```sh
python check_submission.py --submission-dir . --saved-only
```

This mode leaves the seven execution checks `NOT_RUN` and cannot certify a complete submission. Passing the old saved-record checks does not substitute for passing the new model/evaluator execution checks.

Keep `metadata.yaml` unchanged. Package your code, own portable artifacts and results at the ZIP root. Exclude `_course_check/`, the supplied pretrained copy, data, local caches and virtual environments. Never include tokens or passwords. The same public runner and interfaces are used by the organizer; hosted inputs may contain additional short openings and controlled examples.

---

# Project notes (Practical 1)

**Systems:** own GRU (`gru`), TinyStories-33M, Qwen3-0.6B, HuggingFaceTB/SmolLM2-135M (`chosen`), and the improved TinyStories (3 candidates + simple rule selection). Code: `solution.py`, `train.py`, `evaluator_solution.py`.

**Helper scripts:** `fill_records.py` (model registry and environment), `make_evaluation_checks.py` (controlled evaluator tests), `review_helper.py` (typing in the human ratings).

**AI assistance disclosure:** Claude (Anthropic) helped write and explain the code in this repository (`solution.py`, `train.py`, `evaluator_solution.py` and the helper scripts) and helped draft the report. The training runs, the experiment runs and the checks were executed on my own computer. The human ratings in `results/human_review.jsonl` are my own reading of the texts. I am responsible for the submitted work.
