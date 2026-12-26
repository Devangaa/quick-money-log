import json
import re
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "data" / "raw_examples.json"
LEARNED_PATH = BASE_DIR / "data" / "learned_examples.json"
NON_TX_PATH = BASE_DIR / "data" / "non_transactions.json"
CATEGORIES_PATH = BASE_DIR / "data" / "categories.json"
INTENT_MODEL_PATH = BASE_DIR / "models" / "intent_quicklog.joblib"
CATEGORY_MODEL_DIR = BASE_DIR / "models" / "category_onnx"

CATEGORY_CONFIDENCE_THRESHOLD = 0.25
INTENT_CONFIDENCE_THRESHOLD = 0.90

def _extract_tx_items_simple(tokens: list[str], labels: list[str]) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    cur_type: str | None = None
    cur_parts: list[str] = []
    pending_amt = False

    def flush():
        nonlocal cur_type, cur_parts
        if cur_type and cur_parts:
            items.append((cur_type, " ".join(cur_parts)))
        cur_type = None
        cur_parts = []

    for tok, lbl in zip(tokens, labels):
        if lbl in ("B-EXP", "B-INC"):
            nxt = "expense" if lbl == "B-EXP" else "income"
            if pending_amt and cur_parts:
                flush()
                pending_amt = False
                cur_type = nxt
                cur_parts = [tok]
            elif cur_parts and cur_type == nxt:
                cur_parts.append(tok)
            else:
                cur_type = nxt
                cur_parts = [tok]
        elif lbl in ("I-EXP", "I-INC") and cur_type:
            cur_parts.append(tok)
        elif lbl == "B-AMT":
            if cur_parts:
                flush()
                pending_amt = False
            else:
                pending_amt = True

    if pending_amt and cur_parts:
        flush()
    return items


def _load_categorized_examples(categories: dict[str, dict[str, list[str]]]) -> dict[str, list[tuple[str, str, str]]]:
    """Muat contoh transaksi berlabel 'categories' dari raw_examples.json & learned_examples.json.
    Return: {tx_type: [(item_name, sentence, category), ...]}
    """
    out: dict[str, list[tuple[str, str, str]]] = {"expense": [], "income": []}
    valid_by_type = {t: set(categories.get(t, {}).keys()) for t in ("expense", "income")}

    for path in (TRAIN_PATH, LEARNED_PATH):
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, list):
            continue
        for row in data:
            if not isinstance(row, dict):
                continue
            cats = row.get("categories")
            tokens = row.get("tokens")
            labels = row.get("labels")
            if not (isinstance(cats, list) and cats and isinstance(tokens, list) and isinstance(labels, list)):
                continue
            txs = _extract_tx_items_simple(tokens, labels)
            if not txs:
                continue
            sent = " ".join(str(t) for t in tokens).lower()
            for (tx_type, item_name), cat_name in zip(txs, cats):
                cat_clean = str(cat_name).strip()
                if cat_clean in valid_by_type.get(tx_type, set()):
                    out[tx_type].append((item_name.lower(), sent, cat_clean))
    return out


def clean_item(name: str, tx_type: str) -> str:
    """Harus sama dengan clean() di eval_kategori.py."""
    name = name.lower().strip()
    if tx_type == "income":
        name = re.sub(r"\s+(buat|bwt|bt|untuk|utk|guna)\s+.*$", "", name)
    return name


class CategoryMLClassifier:
    """Klasifikator kategori: multilingual-e5-small fine-tune, dijalankan dengan ONNX int8.
    Model dibuat oleh eval_kategori.py lalu export_onnx.py. Tidak belajar saat runtime.
    """

    def __init__(self, categories: dict[str, dict[str, list[str]]]):
        self.models: dict[str, tuple] = {}
        for tx_type in ("expense", "income"):
            folder = CATEGORY_MODEL_DIR / tx_type
            if not (folder / "model.int8.onnx").exists():
                print(f"PERINGATAN: model kategori {tx_type} tidak ada di {folder}")
                continue
            tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
            session = ort.InferenceSession(str(folder / "model.int8.onnx"), providers=["CPUExecutionProvider"])
            labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
            self.models[tx_type] = (tokenizer, session, labels)

    def build(self, categories: dict[str, dict[str, list[str]]]):
        """Dipanggil cli.py setelah ada keyword baru. Model baru berubah setelah dilatih ulang."""

    def predict(self, item_name: str, tx_type: str, sentence: str = "") -> tuple[str, float]:
        return self.predict_batch([(item_name, tx_type, sentence)])[0]

    def predict_batch(self, items: list[tuple[str, str, str]]) -> list[tuple[str, float]]:
        results: list[tuple[str, float]] = [("Lainnya", 0.0)] * len(items)
        for tx_type, (tokenizer, session, labels) in self.models.items():
            group = [(i, clean_item(n, t)) for i, (n, t, _) in enumerate(items) if t == tx_type and n.strip()]
            for start in range(0, len(group), 32):
                chunk = group[start:start + 32]
                # potong & pad manual, supaya tidak tergantung versi library tokenizers
                rows = []
                for _, text in chunk:
                    ids = list(tokenizer.encode(f"query: {text}").ids)
                    rows.append(ids if len(ids) <= 32 else ids[:31] + ids[-1:])
                width = max(map(len, rows))
                pad = tokenizer.token_to_id("<pad>") or 0
                feed = {
                    "input_ids": np.array([r + [pad] * (width - len(r)) for r in rows], dtype=np.int64),
                    "attention_mask": np.array([[1] * len(r) + [0] * (width - len(r)) for r in rows], dtype=np.int64),
                }
                logits = session.run(["logits"], feed)[0]
                exp = np.exp(logits - logits.max(axis=1, keepdims=True))
                probs = exp / exp.sum(axis=1, keepdims=True)
                for (i, _), p in zip(chunk, probs):
                    results[i] = (labels[int(p.argmax())], float(p.max()))
        return results


def train_and_save_intent_model() -> Pipeline | None:
    """Latih model Intent (transaksi vs non_transaksi) dan simpan ke models/intent_quicklog.joblib."""
    if not TRAIN_PATH.exists() or not NON_TX_PATH.exists():
        return None

    texts, labels = [], []
    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        for item in json.load(f):
            texts.append(" ".join(item["tokens"]).lower())
            labels.append("transaction")

    if LEARNED_PATH.exists():
        with open(LEARNED_PATH, "r", encoding="utf-8") as f:
            for item in json.load(f):
                texts.append(" ".join(item["tokens"]).lower())
                labels.append("transaction")

    with open(NON_TX_PATH, "r", encoding="utf-8") as f:
        for line in json.load(f):
            texts.append(str(line).lower())
            labels.append("non_transaction")

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", alpha=0.5)),
    ])
    pipe.fit(texts, labels)

    INTENT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, INTENT_MODEL_PATH)
    return pipe


def load_intent_model() -> Pipeline | None:
    if INTENT_MODEL_PATH.exists():
        return joblib.load(INTENT_MODEL_PATH)
    return train_and_save_intent_model()


def is_non_transaction_intent(
    intent_model: Pipeline | None,
    raw_text: str,
    threshold: float = INTENT_CONFIDENCE_THRESHOLD,
) -> tuple[bool, float]:
    """Kembalikan (True, prob) jika model yakin >= threshold bahwa input bukan transaksi."""
    if intent_model is None or not raw_text.strip():
        return False, 0.0
    probs = intent_model.predict_proba([raw_text.lower()])[0]
    classes = list(intent_model.classes_)
    if "non_transaction" not in classes:
        return False, 0.0
    prob = float(probs[classes.index("non_transaction")])
    return prob >= threshold, prob