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
        letters = "".join(input(f"Input word (2–{max_length} letters): ").lower().split())
        if 2 <= len(letters) <= max_length and re.fullmatch(r"[a-z]+", letters):
            return letters
        print(f"Enter 2–{max_length} letters from A to Z.")


def ask_start(letters:str):
    while True:
        again = False

        start = input("Start with [random]: ").strip().lower()
        if start in {"", "random"}:
            return None
        letters2 = letters
        for letter in start:
            if letter not in letters2:
                print("Choose letters from the anagram, or leave this blank for random.")
                again = True
                break
            letters2 = letters2.replace(letter,"",1)
            
        if again:
            continue
        return start


def ask_result_count():
    while True:
        raw = input("How many generations? [20]: ").strip()
        try:
            count = int(raw) if raw else 20
        except ValueError:
            count = 0
        if count > 0:
            return count
        print("Enter a positive whole number.")


def generate_candidates(model, letters, start, count, rng):
    prefix_width = model.inputs[0].shape[1]
    ids = [ALPHABET.index(letter) for letter in letters]
    initial_counts = np.bincount(ids, minlength=26)
    free_counts = initial_counts.copy()
    if start is not None:
        prefix_all = tuple()
        for letter in start:
            start_id = ALPHABET.index(letter)
            # Stop early if we've sampled every possible permutation for this start.
            if start_id is not None:
                prefix_all += (start_id,)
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

    results = {}
    seen = set()
    for _ in range(count):
        if start is not None:
            prefix = prefix_all
        else:
            prefix = (int(rng.choice(ids)),)
        
        for _ in range(len(letters) - len(prefix)):
            available, probabilities = next_distribution(prefix)
            prefix += (int(rng.choice(available, p=probabilities)),)

        candidate = "".join(ALPHABET[letter_id] for letter_id in prefix)
        if candidate not in seen:
            results[candidate] = 1
        else:
            results[candidate] += 1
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

    known_words = [l for l in set(iter_wordlist("en")) if re.fullmatch(r"[a-z]+", l)]
    while True:
        letters = ask_anagram(model.inputs[0].shape[1] + 1)
        start = ask_start(letters)
        count = ask_result_count()
        results = generate_candidates(model, letters, start, count, np.random.default_rng())

        for i, result in enumerate(sorted(results, key=lambda x: (-results[x],x)), 1):
            print(f"{i}. {result} [{results[result]}] {"*" if result in known_words else ""}")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("\nGeneration canceled.") from None
