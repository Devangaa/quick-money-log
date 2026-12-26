import difflib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import questionary
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.key_binding import KeyBindings
from questionary import Style
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from classifiers import (
    CATEGORY_CONFIDENCE_THRESHOLD,
    NON_TX_PATH,
    CategoryMLClassifier,
    is_non_transaction_intent,
    load_intent_model,
    train_and_save_intent_model,
)
from features import (
    CONJUNCTIONS,
    EXPENSE_HINTS,
    FILLER_VERBS,
    INCOME_HINTS,
    KEYWORDS_PATH,
    PROTECTED_WORDS,
    SAFE_COMMON_WORDS,
    UNIT_WORDS,
    is_amount_like,
    reload_keywords,
    sent2features,
    strip_leading_exp_fillers,
)
from llm_helper import (
    VALID_LABELS,
    classify_category_with_llm,
    correct_with_llm,
    get_active_llm_label,
    get_available_llm_choices,
    match_category_by_keyword_detail,
)
from train import BASE_DIR, LEARNED_PATH, MODEL_PATH, TRAIN_PATH, evaluate_model, train_and_save

SLANG_PATH = BASE_DIR / "data" / "slang_map.json"
CATEGORIES_PATH = BASE_DIR / "data" / "categories.json"
ENABLE_OLLAMA_OPTION = True  # Ubah ke False jika ingin menyembunyikan opsi koreksi Ollama
AUTO_CONFIDENCE_THRESHOLD = 0.90

_FILE_MTIMES: dict[Path, float] = {}


def _refresh_configs_if_changed():
    """Muat ulang keywords.json, slang_map.json, dan categories.json jika file diubah."""
    global SLANG_MAP, CATEGORIES, VOCAB_COUNTS, BIGRAM_COUNTS, SKELETON_INDEX
    changed_keywords = False

    if KEYWORDS_PATH.exists():
        mtime = KEYWORDS_PATH.stat().st_mtime
        if _FILE_MTIMES.get(KEYWORDS_PATH) != mtime:
            _FILE_MTIMES[KEYWORDS_PATH] = mtime
            reload_keywords()
            changed_keywords = True

    if SLANG_PATH.exists():
        mtime = SLANG_PATH.stat().st_mtime
        if _FILE_MTIMES.get(SLANG_PATH) != mtime:
            _FILE_MTIMES[SLANG_PATH] = mtime
            SLANG_MAP = load_slang_map()

    if CATEGORIES_PATH.exists():
        mtime = CATEGORIES_PATH.stat().st_mtime
        if _FILE_MTIMES.get(CATEGORIES_PATH) != mtime:
            _FILE_MTIMES[CATEGORIES_PATH] = mtime
            CATEGORIES = load_categories()
            _ensure_category_ml().build(CATEGORIES)

    if changed_keywords:
        VOCAB_COUNTS, BIGRAM_COUNTS = _build_vocab()
        SKELETON_INDEX.clear()
        for _w in VOCAB_COUNTS:
            _sk = _consonant_skeleton(_w)
            if len(_sk) >= 3:
                SKELETON_INDEX[_sk].append(_w)

console = Console()

GREEN_SELECT_STYLE = Style([
    ("qmark", "fg:#22c55e bold"),
    ("question", "fg:#dcfce7 bold"),
    ("answer", "fg:#4ade80 bold"),
    ("pointer", "fg:#22c55e bold"),
    ("highlighted", "fg:#22c55e bold"),
    ("selected", "fg:#86efac"),
    ("instruction", "fg:#6b7280"),
])

LABEL_STYLES = {
    "B-EXP": "bold #f87171",
    "I-EXP": "#fca5a5",
    "B-INC": "bold #4ade80",
    "I-INC": "#86efac",
    "B-AMT": "bold #facc15",
    "O": "dim #9ca3af",
}


def load_slang_map() -> dict[str, list[str]]:
    if not SLANG_PATH.exists():
        return {}
    with open(SLANG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


SLANG_MAP = load_slang_map()


def load_categories() -> dict[str, dict[str, list[str]]]:
    if not CATEGORIES_PATH.exists():
        return {"expense": {}, "income": {}}
    with open(CATEGORIES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_categories(categories: dict[str, dict[str, list[str]]]):
    lines = ["{"]
    sections = list(categories.items())
    for s_idx, (tx_type, cats) in enumerate(sections):
        lines.append(f'  "{tx_type}": {{')
        cat_items = list(cats.items())
        for c_idx, (cat_name, kws) in enumerate(cat_items):
            comma = "," if c_idx < len(cat_items) - 1 else ""
            kws_json = json.dumps(kws, ensure_ascii=False)
            lines.append(f'    {json.dumps(cat_name, ensure_ascii=False)}: {kws_json}{comma}')
        s_comma = "," if s_idx < len(sections) - 1 else ""
        lines.append(f"  }}{s_comma}")
    lines.append("}")
    CATEGORIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CATEGORIES_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


CATEGORIES = load_categories()
CATEGORY_ML: CategoryMLClassifier | None = None


def _ensure_category_ml() -> CategoryMLClassifier:
    global CATEGORY_ML
    if CATEGORY_ML is None:
        CATEGORY_ML = CategoryMLClassifier(CATEGORIES)
    return CATEGORY_ML


def _learnable_phrase(words: list[str]) -> str | None:
    """Frasa item utuh yang aman disimpan sebagai keyword, atau None kalau tidak layak."""
    phrase = re.split(r"\s+(?:untuk|utk|buat|bwt|bt)\s+", " ".join(words), maxsplit=1)[0]
    parts = phrase.split()
    generic = (
        INCOME_HINTS | EXPENSE_HINTS | FILLER_VERBS
        | CONJUNCTIONS | UNIT_WORDS | SAFE_COMMON_WORDS
    )
    if not parts or len(parts) > 4 or "+" in words:
        return None  # kalimat terlalu panjang atau gabungan beberapa item
    if len(parts) == 1 and (len(phrase) < 3 or phrase in generic):
        return None
    return phrase


def classify_item_category(
    name: str,
    tx_type: str,
    use_llm_fallback: bool = True,
    sentence: str | None = None,
) -> str:
    """Tentukan kategori dari kata kunci, TF-IDF+LogReg offline (>=90%), lalu fallback ke Gemini."""
    cat_map = CATEGORIES.get(tx_type, {})
    words = [w.lower() for w in name.split() if w.strip()]
    item_words = [w for w in words if w != "+"]
    lower_name = " ".join(item_words)

    # 1. Pencocokan keyword: hanya short-circuit jika sama persis atau frasa spesifik (>= 2 kata)
    matched, exact, matched_kw = match_category_by_keyword_detail(lower_name, tx_type, CATEGORIES)
    if matched and (exact or (matched_kw is not None and len(matched_kw.split()) >= 2)):
        return matched

    # 2. Prediksi offline Ensemble (TF-IDF + ONNX)
    ml_cat, ml_prob = _ensure_category_ml().predict(lower_name, tx_type, sentence=sentence or "")
    if ml_cat in cat_map and ml_prob >= CATEGORY_CONFIDENCE_THRESHOLD:
        return ml_cat

    # 3. Fallback ke Gemini (dengan kalimat asli) & simpan frasa item utuh
    available = list(cat_map.keys())
    if use_llm_fallback and available:
        picked = classify_category_with_llm(
            lower_name, tx_type, available, provider="gemini", sentence=sentence
        )
        if picked in cat_map:
            new_kw = _learnable_phrase(words)
            if new_kw and new_kw not in cat_map[picked]:
                cat_map[picked].append(new_kw)
                save_categories(CATEGORIES)
                _ensure_category_ml().build(CATEGORIES)
            return picked

    return matched or "Lainnya"


def _build_vocab() -> tuple[Counter, dict[str, Counter]]:
    """Bangun kosakata dan frekuensi bigram dari data latih untuk auto-correct typo."""
    unigrams: Counter = Counter()
    bigrams: dict[str, Counter] = defaultdict(Counter)

    for kw_set in (CONJUNCTIONS, INCOME_HINTS, EXPENSE_HINTS, FILLER_VERBS, UNIT_WORDS):
        for kw in kw_set:
            unigrams[kw] += 10

    for path in (TRAIN_PATH, LEARNED_PATH):
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            prev = None
            for tok in item["tokens"]:
                w = tok.lower()
                if is_amount_like(w) or not w.isalpha():
                    prev = None
                    continue
                unigrams[w] += 1
                if prev is not None:
                    bigrams[prev][w] += 1
                prev = w

    return unigrams, bigrams


VOCAB_COUNTS: Counter = Counter()
BIGRAM_COUNTS: dict[str, Counter] = defaultdict(Counter)
SKELETON_INDEX: dict[str, list[str]] = defaultdict(list)
_VOCAB_LOADED = False


def _consonant_skeleton(word: str) -> str:
    return "".join(ch for ch in word if ch not in "aiueo")


def _ensure_vocab_loaded():
    global VOCAB_COUNTS, BIGRAM_COUNTS, SKELETON_INDEX, _VOCAB_LOADED
    if _VOCAB_LOADED:
        return
    VOCAB_COUNTS, BIGRAM_COUNTS = _build_vocab()
    SKELETON_INDEX = defaultdict(list)
    for _w in VOCAB_COUNTS:
        _sk = _consonant_skeleton(_w)
        if len(_sk) >= 3:
            SKELETON_INDEX[_sk].append(_w)
    _VOCAB_LOADED = True


def _category_words() -> set[str]:
    words: set[str] = set()
    for tx_type in ("expense", "income"):
        for kw_list in CATEGORIES.get(tx_type, {}).values():
            for kw in kw_list:
                for part in kw.lower().split():
                    if part.isalpha():
                        words.add(part)
    return words


def autocorrect_tokens(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Perbaiki typo & singkatan konsonan (mis. mkn->makan, grg->goreng) dari kosakata latih."""
    _ensure_vocab_loaded()
    vocab_words = list(VOCAB_COUNTS.keys())
    cat_words = _category_words()
    corrected: list[str] = []
    notes: list[str] = []

    for i, tok in enumerate(tokens):
        w = tok.lower()
        if (
            is_amount_like(w)
            or len(w) <= 2
            or not w.isalpha()
            or w in VOCAB_COUNTS
            or w in SAFE_COMMON_WORDS
            or w in PROTECTED_WORDS
            or w in cat_words
        ):
            corrected.append(tok)
            continue

        is_no_vowel = not any(v in w for v in "aiueo")
        cutoff = 0.65 if is_no_vowel else 0.78
        matches = set(difflib.get_close_matches(w, vocab_words, n=20, cutoff=cutoff))
        skeleton_hits = set(SKELETON_INDEX.get(w, []))
        candidates = matches | skeleton_hits
        if not candidates:
            corrected.append(tok)
            continue

        prev_w = corrected[-1].lower() if corrected else None
        next_w = tokens[i + 1].lower() if i + 1 < len(tokens) else None

        function_words = CONJUNCTIONS | FILLER_VERBS | UNIT_WORDS | SAFE_COMMON_WORDS
        best_cand = None
        best_score = (-1, -1, 0.0, 0)
        for cand in candidates:
            sim = difflib.SequenceMatcher(None, w, cand).ratio()
            is_skel = 1 if cand in skeleton_hits else 0
            # Cegah kata awam berubah ke kata lain yang huruf depannya beda (mis. rantai -> ganti)
            if not is_skel:
                if w[0] != cand[0] and not (len(w) >= 6 and sim >= 0.85):
                    continue
                if sim < 0.80:
                    continue
            ctx_hits = 0
            if prev_w:
                ctx_hits += BIGRAM_COUNTS.get(prev_w, {}).get(cand, 0)
            if next_w:
                ctx_hits += BIGRAM_COUNTS.get(cand, {}).get(next_w, 0)
            # Jangan ubah kata baru menjadi kata hubung/pengisi tanpa bukti konteks bigram
            if cand in function_words and ctx_hits == 0:
                continue
            if is_skel or ctx_hits > 0 or sim >= 0.80:
                score = (1 if ctx_hits > 0 else 0, is_skel, round(sim, 4), ctx_hits + VOCAB_COUNTS[cand])
                if score > best_score:
                    best_score = score
                    best_cand = cand

        if best_cand and best_cand != w:
            corrected.append(best_cand)
            notes.append(f"{tok} → {best_cand}")
        else:
            corrected.append(tok)

    return corrected, notes


def normalize_tokens(tokens: list[str]) -> list[str]:
    """Ubah singkatan/typo umum di SLANG_MAP menjadi kata baku sebelum diproses CRF."""
    normalized = []
    for tok in tokens:
        mapped = SLANG_MAP.get(tok.lower())
        if mapped:
            normalized.extend(mapped)
        else:
            normalized.append(tok)
    return normalized


def tokenize(text: str, return_notes: bool = False):
    """Gabungkan spasi pada nominal, pisah per spasi, normalkan slang, lalu auto-correct typo."""
    normalized_text = re.sub(
        r"\b(\d{1,3}(?:\s+\d{3})+)\b",
        lambda m: re.sub(r"\s+", "", m.group(1)),
        text.strip(),
    )
    normalized_text = re.sub(r"\b(rp\.?)\s+(?=\d)", "rp", normalized_text, flags=re.IGNORECASE)
    normalized_text = re.sub(
        r"(\d+(?:[.,]\d+)?)\s+(rb|ribu|k|jt|juta)\b",
        r"\1\2",
        normalized_text,
        flags=re.IGNORECASE,
    )
    unit_pattern = "|".join(sorted(UNIT_WORDS, key=len, reverse=True))
    normalized_text = re.sub(
        rf"\b(\d+(?:[.,]\d+)?)\s*({unit_pattern})\b",
        r"\1 \2",
        normalized_text,
        flags=re.IGNORECASE,
    )
    raw_tokens = normalized_text.split()
    cleaned = [tok.strip(",;.\"'`()[]{}") for tok in raw_tokens if tok.strip(",;.\"'`()[]{}")]
    slang_fixed = normalize_tokens(cleaned)
    final_tokens, notes = autocorrect_tokens(slang_fixed)
    if return_notes:
        return final_tokens, notes
    return final_tokens


def parse_amount(token: str) -> int:
    match = re.match(r"^(?:rp\.?)?(\d+(?:[.,]\d+)?)(rb|ribu|k|jt|juta)?$", token.lower())
    if not match:
        return 0

    num_str, unit = match.group(1), match.group(2) or ""
    if unit in ("rb", "ribu", "k"):
        return round(float(num_str.replace(",", ".")) * 1_000)
    if unit in ("jt", "juta"):
        return round(float(num_str.replace(",", ".")) * 1_000_000)
    if "." in num_str and not unit:
        return int(num_str.replace(".", ""))
    return int(float(num_str.replace(",", ".")))


def group_entities(tokens: list[str], labels: list[str], with_category: bool = False) -> list[dict]:
    transactions = []
    current_type = None
    current_name_parts: list[str] = []
    pending_amount: int | None = None

    def flush_current(amount: int):
        nonlocal current_type, current_name_parts
        if current_type and current_name_parts:
            name = " ".join(current_name_parts)
            tx = {
                "type": current_type,
                "name": name,
                "amount": amount,
            }
            if with_category:
                tx["category"] = classify_item_category(
                    name, current_type, sentence=" ".join(tokens)
                )
            transactions.append(tx)
        current_type = None
        current_name_parts = []

    for tok, lbl in zip(tokens, labels):
        if lbl in ("B-EXP", "B-INC"):
            next_type = "expense" if lbl == "B-EXP" else "income"
            if pending_amount is not None and current_name_parts:
                flush_current(pending_amount)
                pending_amount = None
                current_type = next_type
                current_name_parts = [tok]
            elif current_name_parts and current_type == next_type:
                # 2 item sejenis sebelum ada B-AMT (1 harga total): gabungkan, jangan timpa
                current_name_parts.extend(["+", tok])
            else:
                current_type = next_type
                current_name_parts = [tok]
        elif lbl in ("I-EXP", "I-INC") and current_type:
            current_name_parts.append(tok)
        elif lbl == "B-AMT":
            amt = parse_amount(tok)
            if current_name_parts:
                if pending_amount is not None:
                    flush_current(pending_amount)
                    pending_amount = amt
                else:
                    flush_current(amt)
            else:
                pending_amount = amt

    if pending_amount is not None and current_name_parts:
        flush_current(pending_amount)

    return transactions


def _normalize_pattern(tokens: list[str]) -> list[str]:
    return ["<AMT>" if is_amount_like(tok) else tok.lower() for tok in tokens]


def _load_json_list(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_similar_example(tokens: list[str], threshold: float = 0.80) -> str | None:
    """Cari kalimat mirip (indikasi typo) di raw_examples.json & learned_examples.json."""
    target_str = " ".join(_normalize_pattern(tokens))
    best_match = None
    best_ratio = 0.0

    for item in _load_json_list(TRAIN_PATH) + _load_json_list(LEARNED_PATH):
        cand_str = " ".join(_normalize_pattern(item["tokens"]))
        if cand_str == target_str:
            continue
        ratio = difflib.SequenceMatcher(None, target_str, cand_str).ratio()
        if ratio >= threshold and ratio > best_ratio:
            best_ratio = ratio
            best_match = " ".join(item["tokens"])

    return best_match


def _dump_examples_json(path: Path, data: list[dict]):
    """Simpan daftar contoh dengan array satu baris (mempertahankan semua field seperti categories)."""
    lines = ["["]
    for idx, item in enumerate(data):
        body = ",\n".join(
            f'    {json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}'
            for k, v in item.items()
        )
        comma = "," if idx < len(data) - 1 else ""
        lines.append("  {\n" + body + "\n  }" + comma)
    lines.append("]")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_learned_example(tokens: list[str], labels: list[str]) -> str:
    """Simpan atau perbarui contoh di learned_examples.json; cek pola duplikat (<AMT>)."""
    new_pattern = _normalize_pattern(tokens)

    for item in _load_json_list(TRAIN_PATH):
        if _normalize_pattern(item["tokens"]) == new_pattern and item["labels"] == labels:
            return "duplicate"

    data = _load_json_list(LEARNED_PATH)
    status = "added"
    for item in data:
        if _normalize_pattern(item["tokens"]) == new_pattern:
            if item["labels"] == labels:
                return "duplicate"
            item["tokens"] = tokens
            item["labels"] = labels
            item.pop("categories", None)
            status = "updated"
            break
    else:
        data.append({"tokens": tokens, "labels": labels})

    _dump_examples_json(LEARNED_PATH, data)
    return status


def save_new_slang_pairs(orig_tokens: list[str], fixed_tokens: list[str]) -> list[str]:
    """Simpan pasangan typo/singkatan 1-ke-1 ke slang_map.json jika panjang token sama."""
    if len(orig_tokens) != len(fixed_tokens):
        return []

    added_pairs = []
    for orig, fixed in zip(orig_tokens, fixed_tokens):
        orig_l = orig.lower()
        fixed_l = fixed.lower()
        if orig_l != fixed_l and not is_amount_like(orig_l) and orig_l not in SLANG_MAP:
            SLANG_MAP[orig_l] = [fixed_l]
            added_pairs.append(f"{orig_l} -> {fixed_l}")

    if added_pairs:
        SLANG_PATH.parent.mkdir(parents=True, exist_ok=True)
        slang_lines = ["{"]
        items_list = list(SLANG_MAP.items())
        for idx, (k, v) in enumerate(items_list):
            comma = "," if idx < len(items_list) - 1 else ""
            slang_lines.append(f'  {json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}{comma}')
        slang_lines.append("}")
        with open(SLANG_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(slang_lines) + "\n")
    return added_pairs


def render_header(notice: str | None = None, auto_learn: bool = True, auto_provider: str = "ollama"):
    """Bersihkan layar dan tampilkan header agent hijau ala terminal modern."""
    if sys.stdin.isatty():
        if os.name == "nt":
            os.system("cls")
        else:
            console.clear()
        console.print()

    if auto_learn:
        mode_badge = f"Auto-Learn ON ({get_active_llm_label(auto_provider)})"
    else:
        mode_badge = "Manual"
    title = Text()
    title.append("● ", style="bold #22c55e")
    title.append("Quick-Log Finance Agent", style="bold #dcfce7")
    providers = "CRF + Ollama + Gemini" if ENABLE_OLLAMA_OPTION else "CRF + Gemini"
    title.append(f"  •  {providers}  •  {mode_badge}", style="#86efac")

    row = Table.grid(expand=True)
    row.add_column(justify="left", style="#e5e7eb")
    row.add_column(justify="right", no_wrap=True)

    cmds = Text()
    cmds.append("alt+l", style="bold #4ade80")
    cmds.append(": mode  •  ", style="#9ca3af")
    cmds.append("alt+m", style="bold #4ade80")
    cmds.append(": model  •  ", style="#9ca3af")
    cmds.append("kategori", style="bold #4ade80")
    cmds.append(": atur  •  ", style="#9ca3af")
    cmds.append("latih", style="bold #4ade80")
    cmds.append(": latih  •  ", style="#9ca3af")
    cmds.append("test", style="bold #4ade80")
    cmds.append(": uji  •  ", style="#9ca3af")
    cmds.append("ctrl+c", style="bold #4ade80")
    cmds.append(": tutup", style="#9ca3af")

    row.add_row("Input transaksi bebas", cmds)

    console.print(
        Panel(
            row,
            title=title,
            title_align="left",
            border_style="#22c55e",
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )
    if notice:
        console.print(f"  [bold #4ade80]{notice}[/bold #4ade80]\n")


def print_prediction(tokens: list[str], labels: list[str], title: str = "Prediksi CRF"):
    token_table = Table(
        box=box.SIMPLE_HEAD,
        border_style="#166534",
        header_style="bold #86efac",
        pad_edge=False,
    )
    token_table.add_column("#", style="dim #6b7280", width=3, justify="right")
    token_table.add_column("Token", style="bold #f0fdf4", min_width=16)
    token_table.add_column("Label", min_width=8)

    for idx, (tok, lbl) in enumerate(zip(tokens, labels), start=1):
        lbl_style = LABEL_STYLES.get(lbl, "white")
        token_table.add_row(str(idx), tok, f"[{lbl_style}]{lbl}[/{lbl_style}]")

    items = group_entities(tokens, labels, with_category=True)
    summary_lines = []
    if not items:
        summary_lines.append("[dim #9ca3af](tidak ada transaksi terdeteksi)[/dim #9ca3af]")
    else:
        for item in items:
            is_inc = item["type"] == "income"
            badge = "[bold #4ade80][+] Pemasukan  [/bold #4ade80]" if is_inc else "[bold #f87171][-] Pengeluaran[/bold #f87171]"
            cat = item.get("category", "Lainnya")
            amount_str = f"Rp{item['amount']:,}".replace(",", ".")
            amt_color = "#4ade80" if is_inc else "#facc15"
            summary_lines.append(
                f"{badge}  [#86efac]{cat:<22}[/#86efac]  [bold #f0fdf4]{item['name']:<22}[/bold #f0fdf4] [{amt_color}]{amount_str}[/{amt_color}]"
            )

    console.print(
        Panel(
            token_table,
            title=f"[bold #22c55e]{title}[/bold #22c55e]",
            title_align="left",
            border_style="#16a34a",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )
    console.print(
        Panel(
            "\n".join(summary_lines),
            title="[bold #86efac]Ringkasan Transaksi[/bold #86efac]",
            title_align="left",
            border_style="#15803d",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )


def select_option(prompt: str, options: list[tuple[str, str]]) -> str:
    """Menu pilihan modern memakai questionary (fallback ke input jika non-interaktif)."""
    if not sys.stdin.isatty():
        console.print(f"\n[bold #86efac]{prompt}[/bold #86efac]")
        for key, label in options:
            console.print(f"  [bold #22c55e][{key}][/bold #22c55e] {label}")
        raw = input("Pilihan > ").strip().lower()
        valid_keys = {key for key, _ in options}
        return raw if raw in valid_keys else options[-1][0]

    choices = [questionary.Choice(title=label, value=key) for key, label in options]
    console.print()
    q = questionary.select(
        prompt,
        choices=choices,
        style=GREEN_SELECT_STYLE,
        pointer="❯",
        instruction="(↑/↓ pilih, Enter konfirmasi)",
    )
    output = q.application.output
    orig_show_cursor = output.show_cursor
    output.show_cursor = output.hide_cursor
    output.hide_cursor()
    try:
        result = q.ask()
    finally:
        output.show_cursor = orig_show_cursor
        orig_show_cursor()
        output.flush()
    return result if result is not None else options[-1][0]


def save_non_transaction_example(raw_text: str) -> bool:
    """Simpan kalimat non-transaksi baru ke non_transactions.json jika belum ada."""
    cleaned = raw_text.strip().lower()
    if not cleaned:
        return False
    data = []
    if NON_TX_PATH.exists():
        with open(NON_TX_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    if cleaned in {str(x).strip().lower() for x in data}:
        return False
    data.append(cleaned)
    NON_TX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NON_TX_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return True


def _run_llm_correction(tokens: list[str], provider: str) -> tuple[bool, list[str], list[str]] | None:
    label = get_active_llm_label(provider)
    while True:
        with console.status(f"[bold #22c55e]Menghubungi {label}...[/bold #22c55e]", spinner="dots"):
            try:
                is_tx, ai_tokens, ai_labels = correct_with_llm(tokens, provider=provider)
                break
            except RuntimeError as err:
                error_msg = str(err)

        console.print()
        console.print(
            Panel(
                f"[#fecaca]{error_msg}[/#fecaca]",
                title=f"[bold #f87171]Kendala {label}[/bold #f87171]",
                title_align="left",
                border_style="#ef4444",
                box=box.ROUNDED,
                padding=(1, 2),
            )
        )
        action = select_option(
            "Apa yang ingin dilakukan?",
            [
                ("retry", f"Coba lagi ({label})"),
                ("exit", "Keluar / kembali"),
            ],
        )
        if action != "retry":
            return None

    console.print()
    if not is_tx:
        console.print(
            Panel(
                f"[#fde68a]{label} mendeteksi kalimat ini bukan transaksi keuangan (obrolan, rencana, atau pembatalan).[/#fde68a]",
                title=f"[bold #facc15]Hasil Verifikasi {label}[/bold #facc15]",
                title_align="left",
                border_style="#eab308",
                box=box.ROUNDED,
                padding=(1, 2),
            )
        )
    else:
        print_prediction(ai_tokens, ai_labels, title=f"Hasil Koreksi {label}")
    return is_tx, ai_tokens, ai_labels


def prompt_feedback(tokens: list[str], pred_labels: list[str], crf) -> tuple[object, str | None]:
    """Alur feedback dengan pilihan Gemini (atau Ollama jika diaktifkan) dan manual."""
    ollama_label = get_active_llm_label("ollama")
    gemini_label = get_active_llm_label("gemini")

    menu_options = [("save", "Ya, simpan & latih ulang model CRF")]
    if ENABLE_OLLAMA_OPTION:
        menu_options.append(("ollama", f"Koreksi pakai {ollama_label}"))
    menu_options.extend([
        ("gemini", f"Koreksi pakai {gemini_label}"),
        ("manual", "Koreksi label secara manual"),
        ("skip", "Lewati"),
    ])

    choice = select_option("Apakah hasil prediksi sudah benar?", menu_options)

    tokens_to_save = tokens
    labels_to_save = pred_labels
    new_slang_pairs: list[str] = []

    if choice == "save":
        pass
    elif choice == "ollama":
        res = _run_llm_correction(tokens, "ollama")
        if res is None:
            return crf, "Koreksi Ollama dibatalkan."
        is_tx, ai_tokens, ai_labels = res
        if not is_tx:
            return crf, "AI mendeteksi kalimat ini bukan transaksi (tidak disimpan)."

        sub = select_option(
            f"Tindakan untuk hasil {ollama_label}:",
            [
                ("save", "Simpan hasil Ollama & latih ulang model"),
                ("gemini", f"Revisi lagi dengan {gemini_label}"),
                ("cancel", "Batal, jangan simpan"),
            ],
        )
        if sub == "cancel":
            return crf, "Hasil Ollama dibatalkan."
        if sub == "gemini":
            res_gem = _run_llm_correction(tokens, "gemini")
            if res_gem is None:
                return crf, "Revisi Gemini dibatalkan."
            is_tx_g, ai_tokens, ai_labels = res_gem
            if not is_tx_g:
                return crf, "Gemini mendeteksi kalimat ini bukan transaksi (tidak disimpan)."
            confirm = select_option(
                f"Simpan hasil revisi {gemini_label}?",
                [
                    ("save", "Ya, simpan & latih ulang model"),
                    ("cancel", "Batal, jangan simpan"),
                ],
            )
            if confirm != "save":
                return crf, "Hasil Gemini dibatalkan."

        tokens_to_save = ai_tokens
        labels_to_save = ai_labels
        new_slang_pairs = save_new_slang_pairs(tokens, ai_tokens)
    elif choice == "gemini":
        res = _run_llm_correction(tokens, "gemini")
        if res is None:
            return crf, "Koreksi Gemini dibatalkan."
        is_tx, ai_tokens, ai_labels = res
        if not is_tx:
            return crf, "Gemini mendeteksi kalimat ini bukan transaksi (tidak disimpan)."
        confirm = select_option(
            f"Simpan hasil {gemini_label}?",
            [
                ("save", "Ya, simpan & latih ulang model"),
                ("cancel", "Batal, jangan simpan"),
            ],
        )
        if confirm != "save":
            return crf, "Hasil Gemini dibatalkan."
        tokens_to_save = ai_tokens
        labels_to_save = ai_labels
        new_slang_pairs = save_new_slang_pairs(tokens, ai_tokens)
    elif choice == "manual":
        label_desc = {
            "B-EXP": "B-EXP  (awal nama pengeluaran)",
            "I-EXP": "I-EXP  (lanjutan nama pengeluaran)",
            "B-INC": "B-INC  (awal sumber pemasukan)",
            "I-INC": "I-INC  (lanjutan sumber pemasukan)",
            "B-AMT": "B-AMT  (nominal uang)",
            "O": "O      (kata pengantar / bukan item)",
        }
        label_order = ["B-EXP", "I-EXP", "B-INC", "I-INC", "B-AMT", "O"]
        console.print(f"\n[bold #86efac]Kalimat ({len(tokens)} kata):[/bold #86efac] {' '.join(tokens)}")
        corrected: list[str] = []
        for idx, (tok, pred_lbl) in enumerate(zip(tokens, pred_labels), start=1):
            ordered = [pred_lbl] + [l for l in label_order if l != pred_lbl]
            opts = [
                (lbl, f"{label_desc[lbl]}  [prediksi]" if lbl == pred_lbl else label_desc[lbl])
                for lbl in ordered
            ]
            opts.append(("__cancel__", "Batal koreksi manual"))
            picked = select_option(f"[{idx}/{len(tokens)}] Label untuk '{tok}':", opts)
            if picked == "__cancel__":
                return crf, "Koreksi manual dibatalkan."
            corrected.append(picked)
        labels_to_save = corrected
        console.print()
        print_prediction(tokens, labels_to_save, title="Hasil Koreksi Manual")
    else:
        return crf, None

    similar = find_similar_example(tokens_to_save)
    if similar:
        console.print(f"\n[bold #facc15][!] Terdeteksi pola mirip (kemungkinan typo):[/bold #facc15] \"{similar}\"")
        keep = select_option(
            "Tetap simpan sebagai variasi baru?",
            [
                ("no", "Tidak, batalkan simpan (itu cuma typo)"),
                ("yes", "Ya, tetap simpan & latih ulang"),
            ],
        )
        if keep != "yes":
            return crf, "Tidak disimpan (terdeteksi mirip data yang sudah ada)."

    status = save_learned_example(tokens_to_save, labels_to_save)
    if status == "duplicate":
        return crf, "Pola kalimat sudah ada di data latih (tidak disimpan ulang)."

    with console.status("[bold #22c55e]Melatih ulang model CRF...[/bold #22c55e]", spinner="dots"):
        crf = train_and_save(verbose=False)
        global VOCAB_COUNTS, BIGRAM_COUNTS
        VOCAB_COUNTS, BIGRAM_COUNTS = _build_vocab()

    slang_note = f" | Slang baru: {', '.join(new_slang_pairs)}" if new_slang_pairs else ""
    if status == "updated":
        return crf, f"✔ Label diperbarui di {LEARNED_PATH.name} & model dilatih ulang{slang_note}"
    return crf, f"✔ Tersimpan ke {LEARNED_PATH.name} & model dilatih ulang{slang_note}"


def get_prediction_confidence(crf, features: list[dict], pred_labels: list[str]) -> float:
    """Hitung keyakinan minimum CRF di seluruh token pada kalimat."""
    if not features:
        return 0.0
    marginals = crf.predict_marginals_single(features)
    return min(m.get(lbl, 0.0) for m, lbl in zip(marginals, pred_labels))


def find_unknown_tokens(tokens: list[str]) -> list[str]:
    """Cari kata baru yang belum ada di VOCAB_COUNTS maupun SAFE_COMMON_WORDS."""
    _ensure_vocab_loaded()
    return [
        tok
        for tok in tokens
        if tok.isalpha()
        and not is_amount_like(tok)
        and tok.lower() not in VOCAB_COUNTS
        and tok.lower() not in SAFE_COMMON_WORDS
    ]


def auto_learn_step(
    raw_text: str,
    tokens: list[str],
    pred_labels: list[str],
    confidence: float,
    crf,
    intent_model,
    llm_provider: str = "ollama",
):
    """Otomatis catat jika CRF yakin & semua kata dikenal; jika ada kata baru/ragu, cek LLM aktif."""
    items = group_entities(tokens, pred_labels)
    entity_starts = sum(1 for lbl in pred_labels if lbl in ("B-EXP", "B-INC"))
    amount_count = sum(1 for lbl in pred_labels if lbl == "B-AMT")
    is_balanced = bool(items) and entity_starts == len(items) and amount_count == len(items)
    unknown_tokens = find_unknown_tokens(tokens)

    if confidence >= AUTO_CONFIDENCE_THRESHOLD and is_balanced and not unknown_tokens:
        console.print()
        print_prediction(tokens, pred_labels, title=f"Prediksi CRF (Keyakinan {confidence:.0%})")
        console.print("  [bold #4ade80]✔[/bold #4ade80] [dim #9ca3af]CRF yakin — dicatat otomatis tanpa memanggil AI.[/dim #9ca3af]")
        return crf, intent_model

    llm_label = get_active_llm_label(llm_provider)
    if llm_provider.startswith("ollama"):
        llm_short = "Ollama"
    elif llm_provider.startswith("openrouter"):
        llm_short = "OpenRouter"
    else:
        llm_short = "Gemini"
    if unknown_tokens:
        reason = f"Kata baru terdeteksi ({', '.join(unknown_tokens)})"
    else:
        reason = f"CRF ragu (keyakinan {confidence:.0%})"
    console.print(
        f"\n  [bold #facc15]●[/bold #facc15] [#fde68a]{reason} — "
        f"meminta verifikasi otomatis ke {llm_label}...[/#fde68a]"
    )
    res = _run_llm_correction(tokens, llm_provider)
    if res is None:
        return crf, intent_model

    is_tx, ai_tokens, ai_labels = res
    if not is_tx:
        if save_non_transaction_example(raw_text):
            intent_model = train_and_save_intent_model()
            console.print(
                "  [bold #facc15]✔ Auto-Learn:[/bold #facc15] [#d1d5db]ditandai sebagai non-transaksi & model Intent diperbarui.[/#d1d5db]"
            )
        return crf, intent_model

    new_slang_pairs = save_new_slang_pairs(tokens, ai_tokens)
    status = save_learned_example(ai_tokens, ai_labels)

    if status != "duplicate":
        with console.status("[bold #22c55e]Melatih ulang model CRF...[/bold #22c55e]", spinner="dots"):
            crf = train_and_save(verbose=False)
            global VOCAB_COUNTS, BIGRAM_COUNTS
            VOCAB_COUNTS, BIGRAM_COUNTS = _build_vocab()
        slang_note = f" | Slang baru: {', '.join(new_slang_pairs)}" if new_slang_pairs else ""
        console.print(
            f"  [bold #4ade80]✔ Auto-Learn:[/bold #4ade80] [#d1d5db]dipelajari dari {llm_short} & model dilatih ulang{slang_note}[/#d1d5db]"
        )
    else:
        console.print(f"  [bold #4ade80]✔[/bold #4ade80] [dim #9ca3af]Dikoreksi {llm_short} (pola sudah ada di data latih).[/dim #9ca3af]")
    return crf, intent_model


def manage_categories_menu() -> str | None:
    """Menu interaktif untuk melihat atau menambah kategori & kata kunci di categories.json."""
    action = select_option(
        "Pengaturan Kategori Transaksi:",
        [
            ("list", "Lihat daftar kategori & kata kunci"),
            ("add", "Tambah kategori baru"),
            ("kw", "Tambah kata kunci ke kategori yang ada"),
            ("back", "Kembali"),
        ],
    )
    if action == "back":
        return None
    if action == "list":
        console.print()
        for tx_type, title in (("expense", "Kategori Pengeluaran"), ("income", "Kategori Pemasukan")):
            tbl = Table(box=box.SIMPLE_HEAD, border_style="#166534", header_style="bold #86efac")
            tbl.add_column("Kategori", style="bold #4ade80", min_width=22)
            tbl.add_column("Kata Kunci", style="#d1d5db")
            for cat, kws in CATEGORIES.get(tx_type, {}).items():
                tbl.add_row(cat, ", ".join(kws))
            console.print(Panel(tbl, title=f"[bold #22c55e]{title}[/bold #22c55e]", title_align="left", border_style="#16a34a", box=box.ROUNDED))
        return "__LIST__"

    tx_type = select_option(
        "Pilih jenis transaksi:",
        [("expense", "Pengeluaran"), ("income", "Pemasukan")],
    )
    cat_map = CATEGORIES.setdefault(tx_type, {})

    if action == "add":
        cat_name = console.input("\n[bold #86efac]Nama kategori baru >[/bold #86efac] ").strip()
        if not cat_name:
            return "Penambahan kategori dibatalkan."
        raw_kws = console.input("[bold #86efac]Kata kunci awal (pisahkan koma) >[/bold #86efac] ").strip()
        kws = [k.strip().lower() for k in raw_kws.split(",") if k.strip()]
        existing = cat_map.setdefault(cat_name, [])
        for kw in kws:
            if kw not in existing:
                existing.append(kw)
        save_categories(CATEGORIES)
        return f"✔ Kategori '{cat_name}' tersimpan ke {CATEGORIES_PATH.name}."

    if action == "kw":
        if not cat_map:
            return "Belum ada kategori untuk jenis transaksi ini."
        chosen_cat = select_option(
            "Pilih kategori:",
            [(cat, cat) for cat in cat_map.keys()] + [("__cancel__", "Batal")],
        )
        if chosen_cat == "__cancel__":
            return None
        raw_kws = console.input(f"\n[bold #86efac]Kata kunci baru untuk '{chosen_cat}' (pisahkan koma) >[/bold #86efac] ").strip()
        kws = [k.strip().lower() for k in raw_kws.split(",") if k.strip()]
        if not kws:
            return "Tidak ada kata kunci ditambahkan."
        for kw in kws:
            if kw not in cat_map[chosen_cat]:
                cat_map[chosen_cat].append(kw)
        save_categories(CATEGORIES)
        return f"✔ Kata kunci ditambahkan ke '{chosen_cat}'."
    return None


def _read_command_input(session: PromptSession | None) -> str:
    """Baca input dari user; mendukung Alt+L untuk toggle Auto-Learn saat interaktif."""
    if session is None or not sys.stdin.isatty():
        return console.input("\n[bold #22c55e]Catat >[/bold #22c55e] ").strip()
    console.print()
    return session.prompt(HTML("<ansigreen><b>Catat &gt;</b></ansigreen> ")).strip()


NON_MONEY_PREFIXES = {
    "tahun", "thn", "jam", "pukul", "tanggal", "tgl", "halaman", "hal",
    "kode", "nomor", "no", "rt", "rw", "lantai", "lt", "umur", "usia",
}
CANCEL_OR_PLAN_PHRASES = (
    "batal ", "gak jadi ", "nggak jadi ", "tidak jadi ", "ga jadi ", "rencana ",
)


def check_non_transaction(tokens: list[str], raw_text: str, intent_model=None) -> str | None:
    """Deteksi kalimat obrolan biasa atau pembatalan agar tidak keliru tercatat."""
    low_text = raw_text.lower().strip()
    if any(low_text.startswith(p) or f" {p}" in low_text for p in CANCEL_OR_PLAN_PHRASES):
        return "Bukan transaksi (terdeteksi pembatalan atau rencana)."

    amount_indices = [i for i, tok in enumerate(tokens) if is_amount_like(tok)]
    if not amount_indices:
        return "Bukan transaksi (tidak ada nominal rupiah)."

    # Jika angka tidak punya satuan eksplisit (mis. "2026" pada "tahun 2026"),
    # cek apakah didahului konteks non-uang. Token bersatuan uang (30rb, rp5000, 1.5jt) tetap valid.
    valid_amounts = [
        idx for idx in amount_indices
        if any(ch.isalpha() for ch in tokens[idx])
        or idx == 0
        or tokens[idx - 1].lower() not in NON_MONEY_PREFIXES
    ]
    if not valid_amounts:
        return "Bukan transaksi (angka terdeteksi bukan nominal uang)."

    is_non_tx, prob = is_non_transaction_intent(intent_model, raw_text)
    if is_non_tx:
        return f"Bukan transaksi (Intent non-transaksi {prob:.0%})."

    return None


def main():
    if not MODEL_PATH.exists():
        crf = train_and_save(verbose=False)
    else:
        crf = joblib.load(MODEL_PATH)
    intent_model = load_intent_model()

    session = None
    if sys.stdin.isatty():
        kb = KeyBindings()

        @kb.add("escape", "l")
        @kb.add("escape", "L")
        def _toggle_auto_shortcut(event):
            event.app.exit(result="__TOGGLE_AUTO__")

        @kb.add("escape", "m")
        @kb.add("escape", "M")
        def _toggle_model_shortcut(event):
            event.app.exit(result="__TOGGLE_MODEL__")

        session = PromptSession(key_bindings=kb)

    auto_learn = True
    auto_provider = "ollama"
    render_header(auto_learn=auto_learn, auto_provider=auto_provider)

    while True:
        text = _read_command_input(session)
        if not text:
            continue
        _refresh_configs_if_changed()
        if text.lower() in ("exit", "keluar", "quit"):
            console.print("\n[bold #4ade80]Sampai jumpa![/bold #4ade80]")
            break
        if text == "__TOGGLE_AUTO__" or text.lower() == "auto":
            auto_learn = not auto_learn
            state = "ON (otomatis belajar saat ragu)" if auto_learn else "OFF (menu manual)"
            render_header(
                notice=f"✔ Mode Auto-Learn: {state}",
                auto_learn=auto_learn,
                auto_provider=auto_provider,
            )
            continue
        if text == "__TOGGLE_MODEL__":
            cycle = [spec for spec, _ in get_available_llm_choices()]
            if cycle:
                try:
                    nxt_idx = (cycle.index(auto_provider) + 1) % len(cycle)
                except ValueError:
                    nxt_idx = 0
                auto_provider = cycle[nxt_idx]
            render_header(
                notice=f"✔ Model Auto-Learn: {get_active_llm_label(auto_provider)}",
                auto_learn=auto_learn,
                auto_provider=auto_provider,
            )
            continue
        if text.lower() == "kategori":
            notice = manage_categories_menu()
            if notice != "__LIST__":
                render_header(notice=notice, auto_learn=auto_learn, auto_provider=auto_provider)
            continue
        if text.lower() in ("latih", "retrain"):
            render_header(auto_learn=auto_learn, auto_provider=auto_provider)
            console.print()
            crf = train_and_save(verbose=True)
            continue
        if text.lower() in ("test", "uji"):
            render_header(auto_learn=auto_learn, auto_provider=auto_provider)
            console.print()
            evaluate_model(crf)
            continue

        tokens, typo_notes = tokenize(text, return_notes=True)
        non_tx_reason = check_non_transaction(tokens, text, intent_model)
        if non_tx_reason:
            render_header(
                notice=f"[!] {non_tx_reason}",
                auto_learn=auto_learn,
                auto_provider=auto_provider,
            )
            continue

        features = sent2features(tokens)
        pred_labels = strip_leading_exp_fillers(tokens, crf.predict_single(features))

        render_header(auto_learn=auto_learn, auto_provider=auto_provider)
        if typo_notes:
            console.print(f"  [bold #4ade80]Auto-correct:[/bold #4ade80] [#d1d5db]{', '.join(typo_notes)}[/#d1d5db]")

        if auto_learn:
            confidence = get_prediction_confidence(crf, features, pred_labels)
            crf, intent_model = auto_learn_step(
                text, tokens, pred_labels, confidence, crf, intent_model, llm_provider=auto_provider
            )
        else:
            console.print()
            print_prediction(tokens, pred_labels, title="Hasil Prediksi CRF")
            crf, notice = prompt_feedback(tokens, pred_labels, crf)
            render_header(notice=notice, auto_learn=auto_learn, auto_provider=auto_provider)


def print_help():
    help_table = Table.grid(padding=(0, 3))
    help_table.add_column(style="bold #4ade80", no_wrap=True)
    help_table.add_column(style="#e5e7eb")
    help_table.add_row("quicklog start", "Jalankan CLI pencatatan keuangan interaktif")
    help_table.add_row("quicklog train", "Latih ulang model CRF dan tampilkan evaluasi")
    help_table.add_row("quicklog test", "Uji model tersimpan pada test_cases.json tanpa training")
    help_table.add_row("quicklog help", "Tampilkan daftar perintah ini")

    console.print(
        Panel(
            help_table,
            title="[bold #22c55e]● Daftar Perintah Quick-Log[/bold #22c55e]",
            title_align="left",
            border_style="#22c55e",
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )


def entrypoint():
    arg = sys.argv[1].lower() if len(sys.argv) > 1 else "start"
    try:
        if arg == "start":
            main()
        elif arg == "train":
            train_and_save(verbose=True)
        elif arg == "test":
            evaluate_model()
        elif arg in ("help", "-h", "--help"):
            print_help()
        else:
            console.print(f"[bold #facc15][!] Perintah '{arg}' tidak dikenal.[/bold #facc15]")
            print_help()
    except (KeyboardInterrupt, EOFError):
        console.show_cursor(True)
        console.print("\n[bold #4ade80]Sampai jumpa![/bold #4ade80]")


if __name__ == "__main__":
    entrypoint()