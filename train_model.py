"""Train an English-like anagram model and save it as a .keras file."""

import re
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tensorflow import keras
from wordfreq import iter_wordlist


MAX_WORD_LENGTH = 24
DEFAULT_MODEL = Path(__file__).resolve().with_name("anagramizer.keras")
#SEED = 42


def ask_positive_int(label, default):
    while True:
        raw = input(f"{label} [{default:,}]: ").strip()
        if not raw:
            return default
        try:
            value = int(raw.replace(",", ""))
        except ValueError:
            value = 0
        if value > 0:
            return value
        print("Enter a positive whole number.")


def ask_save_path():
    while True:
        raw = input(f"Save model path [{DEFAULT_MODEL.name}]: ").strip().strip('"')
        path = Path(raw).expanduser() if raw else DEFAULT_MODEL
        if not path.suffix:
            path = path.with_suffix(".keras")
        if path.suffix != ".keras" or path.is_dir():
            print("Enter a file path ending in .keras.")
            continue
        if path.exists():
            answer = input(f"Replace {path}? [y/N]: ").strip().lower()
            if answer not in {"y", "yes"}:
                continue
        return path.resolve()


def get_words(limit):
    spelling = re.compile(rf"[a-z]{{3,{MAX_WORD_LENGTH}}}")
    eligible = (
        word for word in iter_wordlist("en")
        if spelling.fullmatch(word) and len(set(word[1:])) > 1
    )
    return list(islice(eligible, limit))


def split_words(words):
    signatures = {word: "".join(sorted(word)) for word in words}
    groups = sorted(set(signatures.values()))
    np.random.default_rng(SEED).shuffle(groups)
    val_count = max(1, round(len(groups) * 0.2)) if len(groups) > 1 else 0
    val_groups = set(groups[:val_count])
    train_words = [word for word in words if signatures[word] not in val_groups]
    val_words = [word for word in words if signatures[word] in val_groups]
    return train_words, val_words


def make_examples(words):
    capacity = sum(len(word) - 1 for word in words)
    prefixes = np.zeros((capacity, MAX_WORD_LENGTH - 1), dtype=np.int32)
    bags = np.zeros((capacity, 26), dtype=np.float32)
    targets = np.empty(capacity, dtype=np.int32)

    row = 0
    for word in words:
        ids = np.array([ord(letter) - ord("a") for letter in word], dtype=np.int32)
        remaining = np.bincount(ids, minlength=26)
        for i in range(1, len(ids)):
            remaining[ids[i - 1]] -= 1
            # The rest of the word is forced if just one distinct letter remains.
            if np.count_nonzero(remaining) < 2:
                break
            prefixes[row, :i] = ids[:i] + 1  # Reserve token 0 for padding.
            bags[row] = remaining
            targets[row] = ids[i]
            row += 1

    return (prefixes[:row], bags[:row]), targets[:row]


def build_model():
    prefix = keras.Input((MAX_WORD_LENGTH - 1,), dtype="int32", name="prefix")
    remaining = keras.Input((26,), dtype="float32", name="remaining")

    embedded = keras.layers.Embedding(27, 32, mask_zero=True)(prefix)
    prefix_features = keras.layers.GRU(64)(embedded)
    bag_features = keras.layers.Dense(32, activation="relu")(remaining)
    features = keras.layers.Concatenate()([prefix_features, bag_features])
    features = keras.layers.Dense(64, activation="relu")(features)
    logits = keras.layers.Dense(26)(features)
    masked_logits = keras.ops.where(remaining > 0, logits, -1e9)

    model = keras.Model((prefix, remaining), masked_logits)
    model.compile(
        optimizer="adam",
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    return model


def main():
    word_limit = ask_positive_int("English words before validation split", 50_000)
    epochs = ask_positive_int("Training epochs", 20)
    batch_size = ask_positive_int("Batch size", 256)
    SEED = ask_positive_int("Random seed", 42)
    save_path = ask_save_path()

    words = get_words(word_limit)
    if len(words) < word_limit:
        print(f"Using all {len(words):,} available words with usable training examples.")
    train_words, val_words = split_words(words)
    train_inputs, train_targets = make_examples(train_words)
    val_data = make_examples(val_words) if val_words else None

    print(f"Training on {len(train_words):,} words ({len(train_targets):,} examples).")
    if val_data is not None:
        print(f"Validating on {len(val_words):,} words ({len(val_data[1]):,} examples).")

    keras.utils.set_random_seed(SEED)
    model = build_model()
    model.fit(
        train_inputs,
        train_targets,
        validation_data=val_data,
        epochs=epochs,
        batch_size=batch_size,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=save_path.parent) as temp_dir:
        staged_model = Path(temp_dir) / save_path.name
        model.save(staged_model)
        staged_model.replace(save_path)
    print(f"Saved model to {save_path}")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("\nTraining canceled.") from None
