import re
from functools import lru_cache
from math import factorial, prod
from pathlib import Path
from string import ascii_lowercase as ALPHABET

import numpy as np
from tensorflow import keras
from wordfreq import iter_wordlist

import textwrap


WORD = 0
OTHER = 1

DEFAULT_MODEL = Path(__file__).resolve().with_name("anagramizer.keras")


def get_model():
    raw = input(f"Model path [{DEFAULT_MODEL.name}]: ").strip().strip('"')
    path = Path(raw).expanduser() if raw else DEFAULT_MODEL
    if not path.is_file():
        raise SystemExit(f"Model file not found: {path}")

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
        raise SystemExit("Model not in right format.")
    
    return model

def ask_sentences(wrap_length):
    global capitals, caps
    raw_sentences = input(f"Input sentence to anagramify: ")
    sentences_list = re.split(r"(?<=[A-Za-z])(?=[^A-Za-z])|(?<=[^A-Za-z])(?=[A-Za-z])", raw_sentences)
    res = []
    for i,word in enumerate(sentences_list):
        if re.fullmatch(r"[A-Za-z]+", word):
            if word.capitalize() == word:
                capitals.append(i)
            elif word.upper() == word:
                caps.append(i)
            for part in textwrap.wrap(word.lower(),wrap_length):
                res.append((WORD,part))
        else:
            res.append((OTHER,word))

    return res

def anagramify_word(model, letters, rng):
    if len(letters) == 1:
        return letters
    
    prefix_width = model.inputs[0].shape[1]
    ids = [ALPHABET.index(letter) for letter in letters]
    counts = np.bincount(ids, minlength=26)

    @lru_cache(maxsize=8192)
    def next_distribution(prefix):
        remaining = counts - np.bincount(prefix, minlength=26)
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

    prefix = (int(rng.choice(ids)),)
    for _ in range(len(letters) - len(prefix)):
        available, probabilities = next_distribution(prefix)
        prefix += (int(rng.choice(available, p=probabilities)),)

    result = "".join(ALPHABET[letter_id] for letter_id in prefix)

    return result

model = get_model()

while True:
    capitals = []
    caps = []

    seen_same = True if input("Make the same words appear consistently? (y/N): ").lower() == "y" else False
    seen_dict = {}
    if seen_same:
        print("Same words will appear consistently.")

    wrap_length = model.inputs[0].shape[1] + 1
    while True:
        try:
            rep = input(f"Segment longer words into parts of length (default {wrap_length}): ")
            if not rep:
                break
            wrap_length = int(rep)
            break
        except:
            print("Please enter a positive integer.")

    sentences = ask_sentences(wrap_length)
    res = ""
    for i, (_type, word) in enumerate(sentences):
        if _type == WORD:
            if seen_same and word in seen_dict:
                if i in capitals:
                    res_word = seen_dict[word].capitalize()
                elif i in caps:
                    res_word = seen_dict[word].upper()
                else:
                    res_word = seen_dict[word]
                res += res_word
                continue
            while True:
                res_word = anagramify_word(model, word, np.random.default_rng())
                if res_word != word or len(word) <= 2:
                    break
            if i in capitals:
                res_word = res_word.capitalize()
            elif i in caps:
                res_word = res_word.upper()
            res += res_word
            if seen_same:
                seen_dict[word] = res_word.lower()
        else:
            res += word
    print(res)