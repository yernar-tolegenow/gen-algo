"""Help you fill results/human_review.jsonl with YOUR OWN ratings.

    python prepare_review.py     (once, creates the empty file)
    python review_helper.py      (shows each text, asks for your scores)

You can stop (Ctrl+C) and run it again: finished records are skipped.
Scale: 0 = bad, 1 = so-so, 2 = good, n = cannot be assessed. See evaluation/rubric.md.
"""
import json

from quality import CRITERIA, KEY, key, read_jsonl

NAMES = {
    "factual_consistency": "factual consistency (no contradiction of the opening?)",
    "coherence": "coherence (events and references make sense?)",
    "progression": "progression (a new event, not just copying?)",
    "language_quality": "language quality (grammar, repetition)",
}

reviews = read_jsonl("results/human_review.jsonl")
requests = {key(r): r for r in read_jsonl("results/requests.jsonl")}
prompts = {r["id"]: r for r in read_jsonl("data/evaluation_prompts.jsonl")}


def save():
    with open("results/human_review.jsonl", "w") as out:
        for row in reviews:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def ask_score():
    while True:
        answer = input("  score (0/1/2, n = cannot judge): ").strip().lower()
        if answer in ("0", "1", "2"):
            return int(answer)
        if answer == "n":
            return None


def ask_evidence(opening, continuation):
    """Optional: paste a short piece of the text that supports your score."""
    evidence = []
    while True:
        piece = input("  quote from the text (Enter = no more): ")
        if not piece:
            return evidence
        if piece in continuation:
            evidence.append({"source": "continuation", "quote": piece})
        elif piece in opening:
            evidence.append({"source": "opening", "quote": piece})
        else:
            print("  -> not an exact piece of the opening or continuation, try again")


for number, row in enumerate(reviews, start=1):
    finished = all(row["criteria"][c]["explanation"].strip() for c in CRITERIA)
    if finished:
        continue
    request = requests[key(row)]
    if row["status"] != "ok":
        for c in CRITERIA:
            row["criteria"][c] = {"score": None, "explanation": "Generation failed.", "evidence": []}
        save()
        continue
    opening = prompts[row["prompt_id"]]["prefix"]
    print("\n" + "=" * 70)
    print(f"Record {number}/{len(reviews)}   {row['prompt_id']}  seed {row['seed']}")
    print("OPENING:     ", opening)
    print("CONTINUATION:", request["continuation"])
    for c in CRITERIA:
        print("\n" + NAMES[c])
        score = ask_score()
        explanation = ""
        while not explanation.strip():
            explanation = input("  one sentence why: ")
        row["criteria"][c] = {
            "score": score,
            "explanation": explanation.strip(),
            "evidence": ask_evidence(opening, request["continuation"]),
        }
    save()
print("\nAll records are rated. Saved to results/human_review.jsonl")
