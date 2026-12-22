"""A small rule-based evaluator for story continuations.

What it judges (simple, transparent rules):
  progression         - does the continuation only copy the opening or loop?
  factual_consistency - does it bring in a capitalised name that the opening never mentioned?
What it does NOT judge (it returns score null and says why):
  coherence, language_quality, and any real contradiction of meaning.
"""
import re

COMMON_CAPITALISED = {"i", "i'm", "i'll", "i've", "i'd", "mom", "dad", "mommy", "daddy", "grandma", "grandpa",
                      "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
                      "january", "february", "march", "april", "may", "june", "july", "august",
                      "september", "october", "november", "december"}
OPENING_QUOTES = "\"'“‘("


def load_evaluator(profile, models_dir):
    return RuleEvaluator()


def split_words(text):
    """List of (clean_word, start, end) for every word; start/end index the original text."""
    words = []
    for match in re.finditer(r"\S+", text):
        clean = re.sub(r"[^\w']", "", match.group().lower())
        if clean:
            words.append((clean, match.start(), match.end()))
    return words


def find_copied_trigram(opening_words, new_words):
    """Share of the continuation's 3-word groups that also occur in the opening,
    plus the position of the first copied group (or None)."""
    seen = {tuple(w[0] for w in opening_words[i : i + 3]) for i in range(len(opening_words) - 2)}
    groups = [new_words[i : i + 3] for i in range(len(new_words) - 2)]
    copied = [g for g in groups if tuple(w[0] for w in g) in seen]
    return len(copied) / max(1, len(groups)), (copied[0] if copied else None)


def find_repeated_bigram(new_words):
    """Share of 2-word groups that are repeats, plus the position of the first repeat."""
    seen, first_repeat, repeats = set(), None, 0
    pairs = [new_words[i : i + 2] for i in range(len(new_words) - 1)]
    for pair in pairs:
        key = (pair[0][0], pair[1][0])
        if key in seen:
            repeats += 1
            first_repeat = first_repeat or pair
        seen.add(key)
    return repeats / max(1, len(pairs)), first_repeat


def quote(text, group):
    """Exact piece of `text` that covers the given words."""
    return text[group[0][1] : group[-1][2]]


def new_names(opening, continuation):
    """Capitalised words in the continuation (not at a sentence start) that the opening never uses."""
    known = {w[0] for w in split_words(opening)}
    found = []
    previous = ""
    for match in re.finditer(r"\S+", continuation):
        token = match.group().lstrip(OPENING_QUOTES)
        clean = re.sub(r"[^\w']", "", token).lower()
        starts_sentence = previous == "" or previous.rstrip("\"'”’)").endswith((".", "!", "?"))
        if token[:1].isupper() and not starts_sentence and clean not in known and clean not in COMMON_CAPITALISED:
            found.append((re.sub(r"[^\w']", "", token), match))
        previous = match.group()
    return found


def rating(score, explanation, evidence=None):
    return {"score": score, "explanation": explanation, "evidence": evidence or []}


class RuleEvaluator:
    def evaluate(self, opening, continuation, rubric):
        new_words = split_words(continuation)
        copy_share, copied = find_copied_trigram(split_words(opening), new_words)
        repeat_share, repeated = find_repeated_bigram(new_words)
        names = new_names(opening, continuation)

        # ---- progression -------------------------------------------------
        evidence = []
        if len(new_words) < 5:
            progression = rating(0, "The continuation has fewer than 5 words, so it adds no story event.")
            if continuation.strip():
                evidence = [{"source": "continuation", "quote": continuation.strip()}]
                progression["evidence"] = evidence
        else:
            if copied:
                evidence.append({"source": "continuation", "quote": quote(continuation, copied)})
            elif repeated:
                evidence.append({"source": "continuation", "quote": quote(continuation, repeated)})
            if copy_share >= 0.5 or repeat_share >= 0.5:
                score, why = 0, "Most of the text copies the opening or repeats itself."
            elif copy_share >= 0.2 or repeat_share >= 0.25:
                score, why = 1, "Part of the text copies the opening or repeats itself."
            else:
                score, why = 2, "No heavy copying or looping found (the rules cannot check relevance)."
                evidence = [{"source": "continuation", "quote": continuation.strip()[:60]}]
            progression = rating(
                score, f"{why} Copied 3-word groups: {copy_share:.2f}; repeated 2-word groups: {repeat_share:.2f}.", evidence
            )

        # ---- factual consistency ----------------------------------------
        if names:
            first_name, match = names[0]
            factual = rating(
                1,
                f"The continuation names '{first_name}', which the opening never mentions: possible new or changed character.",
                [{"source": "continuation", "quote": match.group().lstrip(OPENING_QUOTES)}],
            )
        else:
            factual = rating(None, "Rules can only spot new names. No new name found, but real contradictions need meaning, so we abstain.")

        abstain = "No reliable rule for this criterion; the evaluator abstains."
        return {
            "criteria": {
                "factual_consistency": factual,
                "coherence": rating(None, abstain),
                "progression": progression,
                "language_quality": rating(None, abstain),
            },
            "raw_response": None,
            "metadata": {
                "copy_share": round(copy_share, 3),
                "repeat_share": round(repeat_share, 3),
                "new_names": [n for n, _ in names],
            },
        }
