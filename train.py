"""Train the story GRU on the course data.

    python train.py --config gru_config.json --data-dir data --output-dir artifacts

Writes   <output-dir>/model.pt         best weights (lowest validation NLL)
         <output-dir>/gru_config.json  the config that was used
         <output-dir>/vocab.json       copy of the course vocabulary
         results/training.csv          training log (next to the output folder)
"""
import argparse
import csv
import json
import os
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from solution import build_gru
from tokenizer import encode, read_jsonl


def make_windows(stories, vocab, window):
    """Cut every story into pieces of `window` words, exactly like evaluate_gru.py does.
    Each piece is (inputs, targets); the target of a word is the next word."""
    pieces = []
    for story in stories:
        ids = encode(story["text"], vocab, add_boundaries=True)  # <BOS> ... <EOS>
        for start in range(0, len(ids) - 1, window):
            pieces.append((ids[start : start + window], ids[start + 1 : start + window + 1]))
    return pieces


def make_batch(pieces, pad_id):
    """Put several pieces into one tensor; shorter ones are filled with <PAD>."""
    length = max(len(x) for x, y in pieces)
    inputs = torch.full((len(pieces), length), pad_id, dtype=torch.long)
    targets = torch.full((len(pieces), length), pad_id, dtype=torch.long)
    for row, (x, y) in enumerate(pieces):
        inputs[row, : len(x)] = torch.tensor(x)
        targets[row, : len(y)] = torch.tensor(y)
    return inputs, targets


def average_nll(model, pieces, pad_id, batch_size=64):
    """Average cross-entropy per target word (the number reported in the lab and the report)."""
    model.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(pieces), batch_size):
            inputs, targets = make_batch(pieces[start : start + batch_size], pad_id)
            logits, _ = model(inputs)
            total += float(F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=pad_id, reduction="sum"))
            count += int((targets != pad_id).sum())
    return total / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    settings = config["training"]
    data_dir, output_dir = Path(args.data_dir), Path(args.output_dir)
    results_dir = output_dir.parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(min(4, os.cpu_count()))  # more threads than cores makes it slower
    random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])

    vocab = json.loads((data_dir / "vocab.json").read_text())
    pad_id = vocab["special_ids"]["pad"]
    assert len(vocab["tokens"]) == config["architecture"]["vocab_size"]
    train = make_windows(read_jsonl(data_dir / "train.jsonl"), vocab, settings["window"])
    validation = make_windows(read_jsonl(data_dir / "validation.jsonl"), vocab, settings["window"])
    print(f"{len(train)} training pieces, {len(validation)} validation pieces")

    model = build_gru(config["architecture"])
    print("parameters:", sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])

    log_file = (results_dir / "training.csv").open("w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "target_tokens", "train_nll", "validation_nll", "elapsed_seconds"])

    started = time.time()
    step, seen_tokens = 0, 0
    best = float("inf")
    stop_training = False
    for epoch in range(settings["epochs"]):
        for group in optimizer.param_groups:
            group["lr"] = settings["learning_rate"] * settings["lr_decay_per_epoch"] ** epoch
        random.shuffle(train)
        model.train()
        recent_loss, recent_tokens = 0.0, 0
        batches = range(0, len(train), settings["batch_size"])
        for number, start in enumerate(batches):
            inputs, targets = make_batch(train[start : start + settings["batch_size"]], pad_id)
            logits, _ = model(inputs)
            loss_sum = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=pad_id, reduction="sum")
            tokens = int((targets != pad_id).sum())
            optimizer.zero_grad()
            (loss_sum / tokens).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"])
            optimizer.step()

            step += 1
            seen_tokens += tokens
            recent_loss += float(loss_sum)
            recent_tokens += tokens
            last_batch = number == len(batches) - 1
            if step % settings["log_every_steps"] == 0 and not last_batch:
                log.writerow([step, seen_tokens, recent_loss / recent_tokens, "", time.time() - started])
                log_file.flush()
                print(f"epoch {epoch + 1} step {step}: train NLL {recent_loss / recent_tokens:.3f}")
                recent_loss, recent_tokens = 0.0, 0
            if time.time() - started > settings["max_minutes"] * 60:
                stop_training = True
                break

        # End of an epoch (or of the time budget): measure validation NLL, keep the best weights.
        valid_nll = average_nll(model, validation, pad_id)
        train_nll = recent_loss / max(1, recent_tokens)
        log.writerow([step, seen_tokens, train_nll, valid_nll, time.time() - started])
        log_file.flush()
        print(f"== epoch {epoch + 1} done: train NLL {train_nll:.3f}, validation NLL {valid_nll:.3f}")
        if valid_nll < best:
            best = valid_nll
            torch.save(model.state_dict(), output_dir / "model.pt")
            print("   saved new best model")
        if stop_training:
            print("Time budget reached, stopping.")
            break
    log_file.close()

    used = dict(config, result={"best_validation_nll": best, "steps": step, "minutes": (time.time() - started) / 60})
    (output_dir / "gru_config.json").write_text(json.dumps(used, indent=2) + "\n")
    shutil.copy(data_dir / "vocab.json", output_dir / "vocab.json")
    print("Done. Best validation NLL:", round(best, 4))


if __name__ == "__main__":
    main()
