"""Augmentasi data latih CRF, dibuat di memori saat training (file data tidak diubah).

1. Tukar isi: nama item dan nominal diganti dengan yang lain dari data latih sendiri.
2. Samarkan kata: identitas sebagian kata item disembunyikan, meniru barang yang belum pernah dilihat.

Jalankan `python augment.py` untuk melihat contoh hasil tukar isi.
"""
import json
import random
import re
from pathlib import Path

from features import is_amount_like, sent2features

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SWAP_COUNT = 1000      # kalimat hasil tukar isi
DROPOUT_COUNT = 500    # salinan dengan kata item disamarkan
AMOUNT_FIRST_RATE = 0.15
SEED = 42


def _pattern(tokens):
    return " ".join("<amt>" if is_amount_like(t) else t.lower() for t in tokens)


def _spans(labels):
    """Daftar (awal, akhir, jenis) tiap nama item/sumber pemasukan."""
    spans, i = [], 0
    while i < len(labels):
        if labels[i] in ("B-EXP", "B-INC"):
            kind, j = labels[i][2:], i + 1
            while j < len(labels) and labels[j] == f"I-{kind}":
                j += 1
            spans.append((i, j, kind))
            i = j
        else:
            i += 1
    return spans


def _is_valid(labels):
    prev = "O"
    for lbl in labels:
        if lbl.startswith("I-") and prev[2:] != lbl[2:]:
            return False
        prev = lbl
    return True


def swap_examples(examples, count=SWAP_COUNT, seed=SEED, exclude=()):
    """Buat kalimat baru yang polanya belum ada di data latih maupun `exclude`."""
    rng = random.Random(seed)
    sources = [(list(e["tokens"]), list(e["labels"])) for e in examples if _is_valid(e["labels"])]
    seen = {_pattern(e["tokens"]) for e in examples} | {_pattern(t) for t in exclude}

    # Kumpulan nama unik per jenis dan panjang (1-4 kata), serta nominal
    pool = {"EXP": {}, "INC": {}}
    amounts = []
    for tokens, labels in sources:
        amounts += [t for t, l in zip(tokens, labels) if l == "B-AMT"]
        for a, b, kind in _spans(labels):
            pool[kind].setdefault(min(b - a, 4), set()).add(tuple(tokens[a:b]))
    pool = {k: {n: sorted(v) for n, v in by_len.items()} for k, by_len in pool.items()}

    out = []
    for _ in range(count * 20):
        if len(out) >= count or not sources:
            break
        tokens, labels = rng.choice(sources)
        tokens, labels = list(tokens), list(labels)
        spans = _spans(labels)
        if not spans:
            continue
        for a, b, kind in reversed(spans):  # dari belakang agar indeks tidak bergeser
            name = rng.choice(pool[kind][rng.choice(sorted(pool[kind]))])
            tokens[a:b] = name
            labels[a:b] = [f"B-{kind}"] + [f"I-{kind}"] * (len(name) - 1)
        tokens = [rng.choice(amounts) if l == "B-AMT" else t for t, l in zip(tokens, labels)]

        # "beli sabun 15rb" -> "15rb buat beli sabun"
        if (labels.count("B-AMT") == 1 and labels[-1] == "B-AMT" and len(_spans(labels)) == 1
                and _spans(labels)[0][2] == "EXP" and rng.random() < AMOUNT_FIRST_RATE):
            tokens = [tokens[-1], "buat"] + tokens[:-1]
            labels = [labels[-1], "O"] + labels[:-1]

        key = _pattern(tokens)
        if key not in seen:
            seen.add(key)
            out.append({"tokens": tokens, "labels": labels})
    return out


def dropout_features(examples, count=DROPOUT_COUNT, seed=SEED):
    """Salinan kalimat dengan fitur identitas sebagian kata item dibuang (kata & imbuhan akhir)."""
    rng = random.Random(seed + 1)
    X, y = [], []
    for ex in rng.sample(examples, min(count, len(examples))):
        feats = sent2features(ex["tokens"])
        items = [i for i, l in enumerate(ex["labels"]) if l.endswith(("EXP", "INC"))]
        if not items:
            continue
        for i in rng.sample(items, max(1, round(len(items) * 0.4))):
            for key in ("word.lower", "word.suffix2", "word.suffix3"):
                feats[i].pop(key, None)
            # sembunyikan juga kata ini dari sudut pandang tetangganya
            for off in (-2, -1, 1, 2):
                if 0 <= i + off < len(feats):
                    feats[i + off].pop(f"{-off:+d}:word.lower", None)
        X.append(feats)
        y.append(list(ex["labels"]))
    return X, y


def _load(path):
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_base_examples():
    return _load(DATA_DIR / "raw_examples.json") + _load(DATA_DIR / "learned_examples.json")


def load_test_tokens():
    """Kalimat uji dikecualikan agar skor test tidak bocor."""
    files = [DATA_DIR / "test_cases.json", *sorted((DATA_DIR / "test_cases").glob("*.json"))]
    return [e["tokens"] for f in files for e in _load(f)]


def augmented_data():
    """(X, y) tambahan untuk training."""
    base = load_base_examples()
    swapped = swap_examples(base, exclude=load_test_tokens())
    X = [sent2features(e["tokens"]) for e in swapped]
    y = [e["labels"] for e in swapped]
    X_drop, y_drop = dropout_features(base)
    return X + X_drop, y + y_drop


if __name__ == "__main__":
    base = load_base_examples()
    new = swap_examples(base, exclude=load_test_tokens())
    print(f"{len(new)} kalimat baru dari {len(base)} kalimat asli. Contoh:")
    for e in random.sample(new, min(15, len(new))):
        print("  " + " ".join(f"{t}/{l}" for t, l in zip(e["tokens"], e["labels"])))