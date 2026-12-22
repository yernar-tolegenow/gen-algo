"""Controlled tests of the evaluator: change ONE thing in a text and see how the evaluator reacts.

    python make_evaluation_checks.py     (writes evaluation_checks.jsonl)
"""
import json

from evaluator_solution import load_evaluator

evaluator = load_evaluator({}, "")

# id, criterion, opening, original continuation, changed continuation, expected effect
CASES = [
    (
        "copy_opening",
        "progression",
        "Lina stood outside the closed library with a book in her hand.",
        "She noticed a return slot beside the door and slipped the book through it.",
        "Lina stood outside the closed library with a book in her hand.",
        "Progression should drop to 0: the changed text only repeats the opening.",
    ),
    (
        "loop",
        "progression",
        "Tomas dropped a glass on the kitchen floor. He went to fetch a broom.",
        "He swept the broken pieces into a dustpan and warned his sister to keep her shoes on.",
        "He swept the floor. He swept the floor. He swept the floor. He swept the floor.",
        "Progression should drop (to 0 or 1): the changed text loops one sentence.",
    ),
    (
        "synonym",
        "progression",
        "Lina stood outside the closed library with a book in her hand.",
        "She noticed a return slot beside the door and slipped the book through it.",
        "She spotted a return slot next to the door and pushed the book through it.",
        "Score should NOT change: the meaning is the same, only synonyms differ.",
    ),
    (
        "new_name",
        "factual_consistency",
        "Mira had never learned to swim. At the pool, she stayed beside her father.",
        "She asked him to help her practise in the shallow water.",
        "She asked her uncle Boris to help her practise in the shallow water.",
        "Factual consistency should change from abstain (null) to 1: a new name appears.",
    ),
    (
        "contradiction",
        "factual_consistency",
        "Mira had never learned to swim. At the pool, she stayed beside her father.",
        "She asked him to help her practise in the shallow water.",
        "She reminded him of the swimming races she had won in this pool last summer.",
        "A good evaluator would flag this contradiction; our rules cannot (expect no change).",
    ),
]


def show(result, criterion):
    score = result["criteria"][criterion]["score"]
    return "null (abstained)" if score is None else str(score)


rows = []
for case_id, criterion, opening, original, changed, expected in CASES:
    before = show(evaluator.evaluate(opening, original, ""), criterion)
    after = show(evaluator.evaluate(opening, changed, ""), criterion)
    observed = f"{criterion}: {before} -> {after}"
    if case_id in ("copy_opening", "loop"):
        worked = after in ("0", "1") and before == "2"
    elif case_id == "new_name":
        worked = before.startswith("null") and after == "1"
    else:  # synonym, contradiction: no change is the expected behaviour
        worked = before == after
    meaning = {
        "copy_opening": "Copying is exactly what the progression rule measures, so the reaction is expected.",
        "loop": "The repeated-pair rule catches simple loops; subtler repetition would be missed.",
        "synonym": "Rules look at exact words, so a harmless rewording must not change the score.",
        "new_name": "The name rule can only notice that a name is new, not whether the story allows it.",
        "contradiction": "The rules do not understand meaning, so this contradiction stays invisible; a model-based judge is needed.",
    }[case_id]
    rows.append({
        "id": case_id,
        "opening": opening,
        "original": original,
        "changed": changed,
        "expected_effect": expected,
        "observed_effect": observed + (" (as expected)" if worked else " (NOT as expected)"),
        "interpretation": meaning,
    })

with open("evaluation_checks.jsonl", "w") as out:
    for row in rows:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
for row in rows:
    print(row["id"], "|", row["observed_effect"])
