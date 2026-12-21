import re

CONJUNCTIONS = {
    "dan", "sama", "terus", "trus", "lalu", "habis", "plus", "serta", "tapi"
}
INCOME_HINTS = {
    "dapat", "terima", "gaji", "gajian", "bonus", "transferan", "kembalian",
    "cashback", "tip", "fee", "komisi", "refund", "jual", "jualan", "untung",
    "kiriman", "pemasukan", "dividen", "thr", "hadiah", "pelunasan"
}
EXPENSE_HINTS = {
    "tagihan", "cicilan", "ongkir", "iuran", "langganan", "sewa", "kos",
    "parkir", "bensin", "tol", "ojol", "servis", "pajak"
}
FILLER_VERBS = {
    "beli", "bayar", "tadi", "pagi", "siang", "sore", "malam", "minum",
    "kemarin", "barusan", "buat", "untuk", "ke", "di", "isi", "naik", "jajan"
}
AMOUNT_PATTERN = re.compile(r"^(?:rp\.?)?\d+(?:[.,]\d+)?(?:rb|ribu|k|jt|juta)?$", re.IGNORECASE)


def is_amount_like(word: str) -> bool:
    return bool(AMOUNT_PATTERN.match(word))


def _context_features(prefix: str, word: str) -> dict:
    """Bangun fitur konteks untuk posisi relatif (mis. -1, -2, +1, +2)."""
    w = word.lower()
    return {
        f"{prefix}:word.lower": w,
        f"{prefix}:word.is_amount": is_amount_like(w),
        f"{prefix}:word.is_conj": w in CONJUNCTIONS,
        f"{prefix}:word.is_income_hint": w in INCOME_HINTS,
        f"{prefix}:word.is_expense_hint": w in EXPENSE_HINTS,
        f"{prefix}:word.is_filler": w in FILLER_VERBS,
    }


def word2features(tokens: list[str], i: int) -> dict:
    word = tokens[i]
    word_lower = word.lower()

    features = {
        "bias": 1.0,
        "word.lower": word_lower,
        "word.suffix2": word_lower[-2:],
        "word.suffix3": word_lower[-3:],
        "word.isdigit": word.isdigit(),
        "word.has_digit": any(ch.isdigit() for ch in word),
        "word.is_amount": is_amount_like(word_lower),
        "word.is_conj": word_lower in CONJUNCTIONS,
        "word.is_income_hint": word_lower in INCOME_HINTS,
        "word.is_expense_hint": word_lower in EXPENSE_HINTS,
        "word.is_filler": word_lower in FILLER_VERBS,
    }

    # Konteks 1 dan 2 kata sebelumnya
    if i > 0:
        features.update(_context_features("-1", tokens[i - 1]))
    else:
        features["BOS"] = True  # Beginning of Sentence

    if i > 1:
        features.update(_context_features("-2", tokens[i - 2]))

    # Konteks 1 dan 2 kata sesudahnya
    if i < len(tokens) - 1:
        features.update(_context_features("+1", tokens[i + 1]))
    else:
        features["EOS"] = True  # End of Sentence

    if i < len(tokens) - 2:
        features.update(_context_features("+2", tokens[i + 2]))

    return features


def sent2features(tokens: list[str]) -> list[dict]:
    return [word2features(tokens, i) for i in range(len(tokens))]