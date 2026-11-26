"""Generate English-like pseudowords from the letters of an anagram."""

import re
from functools import lru_cache
from math import factorial, prod
from pathlib import Path
from string import ascii_lowercase as ALPHABET

import numpy as np
from tensorflow import keras
from wordfreq import iter_wordlist


DEFAULT_MODEL = Path(__file__).resolve().with_name("pseudoword.keras")


def ask_anagram(max_length):
    while True:
        letters = "".join(input(f"Anagram (2–{max_length} letters): ").lower().split())
        if 2 <= len(letters) <= max_length and re.fullmatch(r"[a-z]+", letters):
            return letters
        print(f"Enter 2–{max_length} letters from A to Z.")


def ask_start(letters):
    while True:
        start = input("Starting letter [random]: ").strip().lower()
        if start in {"", "random"}:
            return None
        if len(start) == 1 and start in letters:
            return start
        print("Choose one letter from the anagram, or leave this blank for random.")


def ask_result_count():
    while True:
        raw = input("How many results? [5]: ").strip()
        try:
            count = int(raw) if raw else 5
        except ValueError:
            count = 0
        if count > 0:
            return count
        print("Enter a positive whole number.")


def generate_candidates(model, letters, start, count, known_words, rng):
    prefix_width = model.inputs[0].shape[1]
    ids = [ALPHABET.index(letter) for letter in letters]
    initial_counts = np.bincount(ids, minlength=26)
    start_id = ALPHABET.index(start) if start is not None else None

    # Stop early if we've sampled every possible permutation for this start.
    free_counts = initial_counts.copy()
    if start_id is not None:
        free_counts[start_id] -= 1
    possible = factorial(int(free_counts.sum())) // prod(map(factorial, free_counts))

    @lru_cache(maxsize=8192)
    def next_distribution(prefix):
        remaining = initial_counts - np.bincount(prefix, minlength=26)
        available = np.flatnonzero(remaining)
        if len(available) == 1:
            return available, np.ones(1)

        padded = np.zeros((1, prefix_width), dtype=np.int32)
        padded[0, :len(prefix)] = np.asarray(prefix) + 1
        bag = remaining[None, :].astype(np.float32)
        logits = model((padded, bag), training=False)[0].numpy()
        scores = logits[available].astype(np.float64)
        weights = np.exp(scores - scores.max())
        return available, weights / weights.sum()

    results = []
    seen = set()
    for _ in range(max(100, 30 * count)):
        first = int(rng.choice(ids)) if start_id is None else start_id
        prefix = (first,)
        for _ in range(len(letters) - 1):
            available, probabilities = next_distribution(prefix)
            prefix += (int(rng.choice(available, p=probabilities)),)

        candidate = "".join(ALPHABET[letter_id] for letter_id in prefix)
        if candidate not in seen and candidate not in known_words:
            results.append(candidate)
        seen.add(candidate)
        if len(results) == count or len(seen) == possible:
            break

    return results


def main():
    raw = input(f"Model path [{DEFAULT_MODEL.name}]: ").strip().strip('"')
    path = Path(raw).expanduser() if raw else DEFAULT_MODEL
    if not path.is_file():
        raise SystemExit(f"Model file not found: {path}\nRun train_model.py to create it.")

    try:
        model = keras.models.load_model(path, compile=False)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Could not load {path}: {exc}") from None

    if (
        len(model.inputs) != 2
        or len(model.inputs[0].shape) != 2
        or model.inputs[0].shape[1] is None
        or tuple(model.inputs[1].shape[1:]) != (26,)
        or len(model.outputs) != 1
        or tuple(model.outputs[0].shape[1:]) != (26,)
    ):
        raise SystemExit("Choose a model saved by train_model.py.")

    letters = ask_anagram(model.inputs[0].shape[1] + 1)
    start = ask_start(letters)
    count = ask_result_count()
    known_words = set(iter_wordlist("en"))
    results = generate_candidates(model, letters, start, count, known_words, np.random.default_rng())

    for i, result in enumerate(results, 1):
        print(f"{i}. {result}")
    if len(results) < count:
        print(f"Found {len(results)} of {count} requested pseudowords.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("\nGeneration canceled.") from None
