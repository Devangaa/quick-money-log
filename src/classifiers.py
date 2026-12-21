import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "data" / "raw_examples.json"
LEARNED_PATH = BASE_DIR / "data" / "learned_examples.json"
NON_TX_PATH = BASE_DIR / "data" / "non_transactions.json"
CATEGORIES_PATH = BASE_DIR / "data" / "categories.json"
INTENT_MODEL_PATH = BASE_DIR / "models" / "intent_quicklog.joblib"

CATEGORY_CONFIDENCE_THRESHOLD = 0.90
INTENT_CONFIDENCE_THRESHOLD = 0.90


class CategoryMLClassifier:
    """Klasifikator kategori offline berbasis TF-IDF + LogisticRegression."""

    def __init__(self, categories: dict[str, dict[str, list[str]]]):
        self.models: dict[str, Pipeline] = {}
        self.build(categories)

    def build(self, categories: dict[str, dict[str, list[str]]]):
        self.models.clear()
        for tx_type in ("expense", "income"):
            cat_map = categories.get(tx_type, {})
            texts, labels = [], []
            for cat_name, keywords in cat_map.items():
                for kw in keywords:
                    texts.append(kw.lower())
                    labels.append(cat_name)
                if keywords:
                    texts.append(" ".join(k.lower() for k in keywords))
                    labels.append(cat_name)

            if len(set(labels)) < 2:
                continue

            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
                ("clf", LogisticRegression(max_iter=500, alpha=0.2, class_weight="balanced")),
            ])
            pipe.fit(texts, labels)
            self.models[tx_type] = pipe

    def predict(self, item_name: str, tx_type: str) -> tuple[str, float]:
        pipe = self.models.get(tx_type)
        if pipe is None or not item_name.strip():
            return "Lainnya", 0.0
        probs = pipe.predict_proba([item_name.lower()])[0]
        best_idx = int(probs.argmax())
        return str(pipe.classes_[best_idx]), float(probs[best_idx])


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
