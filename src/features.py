import json
import re
from pathlib import Path

KEYWORDS_PATH = Path(__file__).resolve().parent.parent / "data" / "keywords.json"

CONJUNCTIONS: set[str] = set()
INCOME_HINTS: set[str] = set()
EXPENSE_HINTS: set[str] = set()
FILLER_VERBS: set[str] = set()
UNIT_WORDS: set[str] = set()
SAFE_COMMON_WORDS: set[str] = set()
PROTECTED_WORDS: set[str] = set()
INC_LEAD_FILLERS = {"terima", "dapat", "dapet", "masuk", "diterima", "dapetin"}


def reload_keywords():
    """Muat ulang daftar kata kunci dari data/keywords.json tanpa restart."""
    if not KEYWORDS_PATH.exists():
        return
    with open(KEYWORDS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    mapping = [
        ("conjunctions", CONJUNCTIONS),
        ("income_hints", INCOME_HINTS),
        ("expense_hints", EXPENSE_HINTS),
        ("filler_verbs", FILLER_VERBS),
        ("unit_words", UNIT_WORDS),
        ("safe_common_words", SAFE_COMMON_WORDS),
        ("protected_words", PROTECTED_WORDS),
    ]
    for key, target_set in mapping:
        target_set.clear()
        target_set.update(w.lower() for w in data.get(key, []))


reload_keywords()
AMOUNT_PATTERN = re.compile(
    r"^(rp\.?)?(\d+(?:[.,]\d+)?)(rb|ribu|k|jt|juta)?$",
    re.IGNORECASE,
)


def is_amount_like(word: str) -> bool:
    match = AMOUNT_PATTERN.match(word)
    if not match:
        return False
    prefix, num_str, unit = match.group(1), match.group(2), match.group(3)
    if prefix or unit:
        return True
    digits_only = num_str.replace(".", "").replace(",", "")
    return len(digits_only) >= 3 and int(digits_only) >= 100


def _context_features(prefix: str, word: str) -> dict:
    """Bangun fitur konteks untuk posisi relatif (mis. -1, -2, +1, +2)."""
    w = word.lower()
    return {
        f"{prefix}:word.lower": "<amt>" if is_amount_like(w) else w,
        f"{prefix}:word.is_amount": is_amount_like(w),
        f"{prefix}:word.is_conj": w in CONJUNCTIONS,
        f"{prefix}:word.is_income_hint": w in INCOME_HINTS,
        f"{prefix}:word.is_inc_lead": w in INC_LEAD_FILLERS,
        f"{prefix}:word.is_expense_hint": w in EXPENSE_HINTS,
        f"{prefix}:word.is_filler": w in FILLER_VERBS,
        f"{prefix}:word.is_unit": w in UNIT_WORDS,
    }


def word2features(tokens: list[str], i: int) -> dict:
    word = tokens[i]
    word_lower = word.lower()
    # Nominal diseragamkan agar model tidak menghafal angkanya
    shown = "<amt>" if is_amount_like(word_lower) else word_lower

    # Cari jarak ke nominal berikutnya dan petunjuk di klausa kiri
    dist_next_amt = "none"
    for offset in range(1, len(tokens) - i):
        nxt_w = tokens[i + offset].lower()
        if is_amount_like(nxt_w):
            dist_next_amt = str(offset) if offset <= 3 else "4+"
            break
        if nxt_w in CONJUNCTIONS:
            break

    has_income_left = False
    has_inc_lead_left = False
    has_expense_left = False
    for j in range(i - 1, -1, -1):
        prev_w = tokens[j].lower()
        if is_amount_like(prev_w) or prev_w in CONJUNCTIONS:
            break
        if prev_w in INCOME_HINTS:
            has_income_left = True
        if prev_w in INC_LEAD_FILLERS:
            has_inc_lead_left = True
        if prev_w in EXPENSE_HINTS:
            has_expense_left = True

    has_inc_lead_right = False
    inc_right_verbs = INC_LEAD_FILLERS | {"cair", "keluar"}
    for j in range(i + 1, len(tokens)):
        nxt_w = tokens[j].lower()
        if is_amount_like(nxt_w) or nxt_w in CONJUNCTIONS:
            break
        if nxt_w in inc_right_verbs:
            has_inc_lead_right = True
            break

    # Deteksi konteks lokasi ("di kos", "di depan kos"), sumber pemasukan ("dari kakak"), & frasa waktu ("bulan ini")
    loc_modifiers = {"depan", "belakang", "samping", "dalam", "luar", "sebelah", "atas", "bawah", "dekat", "seberang"}
    prev1 = tokens[i - 1].lower() if i > 0 else ""
    prev2 = tokens[i - 2].lower() if i > 1 else ""
    next1 = tokens[i + 1].lower() if i < len(tokens) - 1 else ""
    after_loc_prep = (prev1 == "di") or (prev2 == "di" and prev1 in loc_modifiers)

    time_nouns = {"hari", "minggu", "bulan", "tahun", "pagi", "siang", "sore", "malam"}
    time_mods = {"ini", "lalu", "depan", "tadi", "kemarin"}
    is_time_phrase = (word_lower in time_nouns and next1 in time_mods) or (
        word_lower in time_mods and prev1 in time_nouns
    )

    clause_has_dari = False
    for j in range(i, -1, -1):
        w_l = tokens[j].lower()
        if j != i and (is_amount_like(w_l) or w_l in CONJUNCTIONS):
            break
        if w_l == "dari":
            clause_has_dari = True
            break
    if not clause_has_dari:
        for j in range(i + 1, len(tokens)):
            w_r = tokens[j].lower()
            if is_amount_like(w_r) or w_r in CONJUNCTIONS:
                break
            if w_r == "dari":
                clause_has_dari = True
                break

    features = {
        "bias": 1.0,
        "word.lower": shown,
        "word.suffix2": shown[-2:],
        "word.suffix3": shown[-3:],
        "word.isdigit": word.isdigit(),
        "word.has_digit": any(ch.isdigit() for ch in word),
        "word.is_amount": is_amount_like(word_lower),
        "word.is_conj": word_lower in CONJUNCTIONS,
        "word.is_income_hint": word_lower in INCOME_HINTS,
        "word.is_inc_lead": word_lower in INC_LEAD_FILLERS,
        "word.is_expense_hint": word_lower in EXPENSE_HINTS,
        "word.is_filler": word_lower in FILLER_VERBS,
        "word.is_unit": word_lower in UNIT_WORDS,
        "clause.dist_next_amt": dist_next_amt,
        "clause.has_income_left": has_income_left,
        "clause.has_inc_lead_left": has_inc_lead_left,
        "clause.has_inc_lead_right": has_inc_lead_right,
        "clause.has_expense_left": has_expense_left,
        "clause.has_dari": clause_has_dari,
        "word.after_loc_prep": after_loc_prep,
        "word.is_time_phrase": is_time_phrase,
    }

    # Konteks 1, 2, dan 3 kata sebelumnya
    if i > 0:
        features.update(_context_features("-1", tokens[i - 1]))
    else:
        features["BOS"] = True  # Beginning of Sentence

    if i > 1:
        features.update(_context_features("-2", tokens[i - 2]))

    if i > 2:
        w_m3 = tokens[i - 3].lower()
        features.update({
            "-3:word.is_income_hint": w_m3 in INCOME_HINTS,
            "-3:word.is_filler": w_m3 in FILLER_VERBS,
            "-3:word.is_conj": w_m3 in CONJUNCTIONS,
        })

    # Konteks 1, 2, dan 3 kata sesudahnya
    if i < len(tokens) - 1:
        features.update(_context_features("+1", tokens[i + 1]))
    else:
        features["EOS"] = True  # End of Sentence

    if i < len(tokens) - 2:
        features.update(_context_features("+2", tokens[i + 2]))

    if i < len(tokens) - 3:
        w_p3 = tokens[i + 3].lower()
        features.update({
            "+3:word.is_amount": is_amount_like(w_p3),
            "+3:word.is_conj": w_p3 in CONJUNCTIONS,
        })

    return features


def sent2features(tokens: list[str]) -> list[dict]:
    return [word2features(tokens, i) for i in range(len(tokens))]


def strip_leading_fillers(tokens: list[str], labels: list[str]) -> list[str]:
    """Pastikan kata pengantar di awal B-EXP (beli, bayar, dll.) maupun B-INC (terima, dapat, masuk, dll.) digeser menjadi O."""
    out = list(labels)
    for i in range(len(out) - 1):
        w = tokens[i].lower()
        if out[i] == "B-EXP" and w in FILLER_VERBS and out[i + 1] == "I-EXP":
            out[i] = "O"
            out[i + 1] = "B-EXP"
        elif out[i] == "B-INC" and w in INC_LEAD_FILLERS and out[i + 1] == "I-INC":
            out[i] = "O"
            out[i + 1] = "B-INC"
    return out


strip_leading_exp_fillers = strip_leading_fillers