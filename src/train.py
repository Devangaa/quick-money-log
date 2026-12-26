import difflib
import json
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import joblib
import questionary
import sklearn_crfsuite
from questionary import Style
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from sklearn_crfsuite import metrics

from classifiers import (
    CATEGORY_CONFIDENCE_THRESHOLD,
    CategoryMLClassifier,
    train_and_save_intent_model,
)
from features import sent2features, strip_leading_fillers
from augment import augmented_data
from llm_helper import (
    batch_label_with_llm,
    classify_categories_batch,
    get_active_llm_label,
    get_available_llm_choices,
    match_category_by_keyword_detail,
)

DOUBT_THRESHOLD = 0.90
GEMINI_BATCH_SIZE = 50
OPENROUTER_BATCH_SIZE = 30
OLLAMA_BATCH_SIZE = 10

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "data" / "raw_examples.json"
LEARNED_PATH = BASE_DIR / "data" / "learned_examples.json"
TEST_DIR = BASE_DIR / "data" / "test_cases"
TEST_PATH = BASE_DIR / "data" / "test_cases.json"
CATEGORIES_PATH = BASE_DIR / "data" / "categories.json"
SLANG_PATH = BASE_DIR / "data" / "slang_map.json"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "crf_quicklog.joblib"
TESTING_DIR = BASE_DIR / "testing"
REPORT_TEMPLATE_PATH = Path(__file__).resolve().parent / "report_template.html"

BULAN_ID = (
    "", "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
)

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


def _load_single_token_slang() -> dict[str, str]:
    if not SLANG_PATH.exists():
        return {}
    with open(SLANG_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        k.lower(): v[0].lower()
        for k, v in raw.items()
        if isinstance(v, list) and len(v) == 1
    }


def load_dataset(
    path: Path,
    progress_callback=None,
    normalize_slang: bool = False,
) -> tuple[list[list[dict]], list[list[str]]]:
    with open(path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    slang_1to1 = _load_single_token_slang() if normalize_slang else {}
    X, y = [], []
    total = len(raw_data)
    step = max(1, total // 20)
    for idx, item in enumerate(raw_data):
        tokens = [str(t).strip() for t in item["tokens"]]
        labels = [str(l).strip() for l in item["labels"]]
        if len(tokens) != len(labels):
            raise ValueError(
                f"Jumlah tokens dan labels tidak sama di {path.name} baris ke-{idx}: "
                f"{len(tokens)} vs {len(labels)}"
            )
        if slang_1to1:
            tokens = [slang_1to1.get(t.lower(), t) for t in tokens]
        X.append(sent2features(tokens))
        y.append(labels)
        if progress_callback and ((idx + 1) % step == 0 or idx + 1 == total):
            progress_callback(idx + 1, total)
    return X, y


def _render_report(
    report: dict,
    labels: list[str],
    test_name: str,
    test_count: int,
    raw_count: int | None = None,
    learned_count: int | None = None,
):
    table = Table(
        box=box.SIMPLE_HEAD,
        border_style="#166534",
        header_style="bold #86efac",
        pad_edge=False,
    )
    table.add_column("Label", min_width=14)
    table.add_column("Precision", justify="right", min_width=10)
    table.add_column("Recall", justify="right", min_width=10)
    table.add_column("F1-Score", justify="right", min_width=10)
    table.add_column("Support", justify="right", min_width=9)

    for lbl in labels:
        row = report.get(lbl, {})
        style = LABEL_STYLES.get(lbl, "white")
        table.add_row(
            f"[{style}]{lbl}[/{style}]",
            f"{row.get('precision', 0.0):.3f}",
            f"{row.get('recall', 0.0):.3f}",
            f"[bold #f0fdf4]{row.get('f1-score', 0.0):.3f}[/bold #f0fdf4]",
            str(int(row.get("support", 0))),
        )

    table.add_section()
    acc = report.get("accuracy", 0.0)
    total_support = int(report.get("weighted avg", {}).get("support", 0))
    table.add_row(
        "[bold #4ade80]accuracy[/bold #4ade80]",
        "",
        "",
        f"[bold #4ade80]{acc:.3f}[/bold #4ade80]",
        str(total_support),
    )

    for avg_key in ("macro avg", "weighted avg"):
        row = report.get(avg_key, {})
        table.add_row(
            f"[#86efac]{avg_key}[/#86efac]",
            f"{row.get('precision', 0.0):.3f}",
            f"{row.get('recall', 0.0):.3f}",
            f"{row.get('f1-score', 0.0):.3f}",
            str(int(row.get("support", 0))),
        )

    console.print(
        Panel(
            table,
            title=f"[bold #22c55e]Evaluasi Model CRF  •  {test_name}[/bold #22c55e]",
            title_align="left",
            border_style="#16a34a",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )
    if raw_count is not None and learned_count is not None:
        total_train = raw_count + learned_count
        console.print(
            f"  [bold #4ade80]✔[/bold #4ade80] [#d1d5db]Data latih:[/#d1d5db] [bold #f0fdf4]{total_train}[/bold #f0fdf4] kalimat "
            f"[dim #9ca3af](raw: {raw_count}, learned: {learned_count})[/dim #9ca3af]  "
            f"[dim #22c55e]•[/dim #22c55e]  [#d1d5db]Model tersimpan:[/#d1d5db] [#86efac]{MODEL_PATH.name}[/#86efac]"
        )
    else:
        console.print(
            f"  [bold #4ade80]✔[/bold #4ade80] [#d1d5db]Data uji:[/#d1d5db] [bold #f0fdf4]{test_count}[/bold #f0fdf4] kalimat  "
            f"[dim #22c55e]•[/dim #22c55e]  [#d1d5db]Model:[/#d1d5db] [#86efac]{MODEL_PATH.name}[/#86efac]"
        )


def _classify_category_offline(
    name: str,
    tx_type: str,
    categories: dict,
    cat_ml: CategoryMLClassifier | None = None,
    sentence: str = "",
    ml_pred: tuple[str, float] | None = None,
) -> str:
    cat_map = categories.get(tx_type, {})
    words = [w.lower() for w in name.split() if w.strip() and w != "+"]
    lower_name = " ".join(words)
    matched, exact, matched_kw = match_category_by_keyword_detail(lower_name, tx_type, categories)
    if matched and (exact or (matched_kw is not None and len(matched_kw.split()) >= 2)):
        return matched

    if ml_pred is not None:
        ml_cat, ml_prob = ml_pred
        if ml_prob >= CATEGORY_CONFIDENCE_THRESHOLD:
            return ml_cat
    elif cat_ml is not None:
        ml_cat, ml_prob = cat_ml.predict(lower_name, tx_type, sentence=sentence)
        if ml_prob >= CATEGORY_CONFIDENCE_THRESHOLD:
            return ml_cat

    if matched:
        return matched

    kw_to_cat = {}
    for cat_name, keywords in cat_map.items():
        for kw in keywords:
            if " " not in kw:
                kw_to_cat.setdefault(kw.lower(), cat_name)
    all_kws = list(kw_to_cat.keys())
    for w in words:
        if len(w) >= 3:
            close = difflib.get_close_matches(w, all_kws, n=1, cutoff=0.80)
            if close:
                return kw_to_cat[close[0]]

    return "Lainnya"


def _extract_tx_items(tokens: list[str], labels: list[str]) -> list[tuple[str, str]]:
    items = []
    cur_type = None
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
                if pending_amt:
                    flush()
                else:
                    flush()
                    pending_amt = False
            else:
                pending_amt = True

    if pending_amt and cur_parts:
        flush()
    return items


def save_html_report(
    test_name: str,
    kalimat: int,
    report: dict,
    kategori: dict[str, int],
    belum_terkategori: list[str],
    extra: dict | None = None,
) -> Path | None:
    """Simpan hasil evaluasi ke file HTML di folder testing/ menggunakan report_template.html."""
    if not REPORT_TEMPLATE_PATH.exists():
        console.print(
            f"  [bold #facc15][!][/bold #facc15] [dim #9ca3af]Template laporan tidak ditemukan: {REPORT_TEMPLATE_PATH.name}[/dim #9ca3af]"
        )
        return None

    now = datetime.now()
    tanggal = f"{now.day} {BULAN_ID[now.month]} {now.year} {now:%H:%M}"
    payload = {
        "file": test_name,
        "model": MODEL_PATH.name,
        "tanggal": tanggal,
        "kalimat": kalimat,
        "report": report,
        "kategori": kategori,
        "belum_terkategori": belum_terkategori,
    }
    if extra:
        payload.update(extra)
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    template = REPORT_TEMPLATE_PATH.read_text(encoding="utf-8")
    html = template.replace("__REPORT_DATA__", safe_json)

    TESTING_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(test_name).stem
    stamp = now.strftime("%Y%m%d_%H%M%S")
    out_path = TESTING_DIR / f"eval_{stem}_{stamp}.html"
    counter = 1
    while out_path.exists():
        out_path = TESTING_DIR / f"eval_{stem}_{stamp}_{counter}.html"
        counter += 1
    out_path.write_text(html, encoding="utf-8")
    return out_path


def _match_gold_to_pred(
    gold_items: list[tuple[str, str]],
    gold_cats: list[str],
    pred_entries: list[dict],
) -> list[tuple[str, str, str, str | None, str | None]]:
    """Pasangkan transaksi gold (tipe, nama, kategori) dengan hasil prediksi (tipe_pred, kategori_pred)."""
    count = min(len(gold_items), len(gold_cats))
    if count == 0:
        return []

    if len(pred_entries) == len(gold_items):
        return [
            (gold_items[k][0], gold_items[k][1], gold_cats[k], pred_entries[k]["type"], pred_entries[k]["cat"])
            for k in range(count)
        ]

    used: set[int] = set()
    pairs: list[tuple[str, str, str, str | None, str | None]] = []
    for k in range(count):
        g_type, g_name = gold_items[k]
        g_cat = gold_cats[k]
        g_words = set(g_name.lower().split())
        best_idx = None
        best_score = -1.0
        for p_idx, pe in enumerate(pred_entries):
            if p_idx in used or pe["type"] != g_type:
                continue
            p_words = set(pe["name"].lower().split())
            inter = len(g_words & p_words)
            union = len(g_words | p_words) or 1
            score = inter / union
            if score > best_score and inter > 0:
                best_score = score
                best_idx = p_idx
        # Jika tidak ada pasangan setipe, cek lintas tipe (artinya CRF salah B-EXP ↔ B-INC)
        if best_idx is None:
            for p_idx, pe in enumerate(pred_entries):
                if p_idx in used:
                    continue
                p_words = set(pe["name"].lower().split())
                inter = len(g_words & p_words)
                union = len(g_words | p_words) or 1
                score = inter / union
                if score > best_score and inter > 0:
                    best_score = score
                    best_idx = p_idx
        if best_idx is not None:
            used.add(best_idx)
            pairs.append((g_type, g_name, g_cat, pred_entries[best_idx]["type"], pred_entries[best_idx]["cat"]))
        else:
            pairs.append((g_type, g_name, g_cat, None, None))
    return pairs


def evaluate_categories(
    raw_test_data: list[dict],
    y_pred: list[list[str]],
    test_name: str,
    out_stats: dict | None = None,
    render: bool = True,
    llm_provider: str | None = None,
    llm_indices: set[int] | None = None,
    progress: Progress | None = None,
    task_id=None,
    progress_start: float = 0.0,
    progress_span: float = 100.0,
    step_label: str = "Menguji kategori...",
    warnings_out: list[str] | None = None,
    render_out: list | None = None,
) -> float | None:
    """Evaluasi cakupan dan akurasi kategori (jika dataset memiliki kunci 'categories')."""
    if not CATEGORIES_PATH.exists() or not raw_test_data:
        return None

    def _set_prog(frac: float, desc: str | None = None):
        if progress is not None and task_id is not None:
            kwargs = {"completed": progress_start + progress_span * max(0.0, min(1.0, frac))}
            if desc is not None:
                kwargs["description"] = desc
            progress.update(task_id, **kwargs)

    _set_prog(0.05, f"{step_label} (muat model)")

    with open(CATEGORIES_PATH, "r", encoding="utf-8") as f:
        categories = json.load(f)

    cat_ml = CategoryMLClassifier(categories)
    counts: dict[str, int] = {}
    type_counts: dict[tuple[str, str], int] = {}
    uncategorized: list[str] = []
    total_tx = 0
    slang_1to1 = _load_single_token_slang()

    found: list[dict] = []
    for idx, (item, pred_labels) in enumerate(zip(raw_test_data, y_pred)):
        norm_tokens = [slang_1to1.get(t.lower(), t) for t in item["tokens"]]
        for tx_type, name in _extract_tx_items(norm_tokens, pred_labels):
            found.append({"idx": idx, "type": tx_type, "name": name, "sentence": " ".join(norm_tokens)})

    _set_prog(0.15, f"{step_label} ({len(found)} item)")

    # Item dari kalimat ragu diklasifikasikan AI (dengan konteks kalimat); sisanya offline
    ai_cats: dict[int, str] = {}
    if llm_provider:
        picked = [i for i, f in enumerate(found) if llm_indices is None or f["idx"] in llm_indices]
        if picked:
            if llm_provider.startswith("ollama"):
                llm_short, cat_batch_size = "Ollama", OLLAMA_BATCH_SIZE
            elif llm_provider.startswith("openrouter"):
                llm_short, cat_batch_size = "OpenRouter", OPENROUTER_BATCH_SIZE
            else:
                llm_short, cat_batch_size = "Gemini", GEMINI_BATCH_SIZE
            answers: list[str | None] = []
            if progress is not None and task_id is not None:
                done_ai = 0
                for start in range(0, len(picked), cat_batch_size):
                    chunk_idx = picked[start : start + cat_batch_size]
                    chunk_items = [found[i] for i in chunk_idx]
                    _set_prog(
                        0.15 + 0.45 * (done_ai / len(picked)),
                        f"Kategori {done_ai}/{len(picked)} item ke {llm_short}...",
                    )
                    try:
                        chunk_ans = classify_categories_batch(chunk_items, categories, llm_provider)
                    except RuntimeError as exc:
                        msg = f"Batch kategori {start + 1}-{start + len(chunk_idx)} dilewati: {exc}"
                        if warnings_out is not None:
                            warnings_out.append(msg)
                        else:
                            console.print(f"\n  [bold #facc15][!][/bold #facc15] [#fde68a]{msg}[/#fde68a]")
                        chunk_ans = [None] * len(chunk_idx)
                    answers.extend(chunk_ans)
                    done_ai += len(chunk_idx)
                _set_prog(0.60, f"{step_label} (klasifikasi offline)")
            else:
                with Progress(
                    SpinnerColumn(style="#22c55e"),
                    TextColumn("[bold #86efac]{task.description:<38}"),
                    BarColumn(bar_width=28, style="#1f2937", complete_style="#22c55e", finished_style="#4ade80"),
                    TextColumn("[bold #f0fdf4]{task.percentage:>3.0f}%"),
                    TimeElapsedColumn(),
                    console=console,
                ) as local_progress:
                    local_task_id = local_progress.add_task(
                        f"Kategori {len(picked)} item ke {llm_short}...",
                        total=len(picked),
                    )
                    for start in range(0, len(picked), cat_batch_size):
                        chunk_idx = picked[start : start + cat_batch_size]
                        chunk_items = [found[i] for i in chunk_idx]
                        try:
                            chunk_ans = classify_categories_batch(chunk_items, categories, llm_provider)
                        except RuntimeError as exc:
                            local_progress.console.print(
                                f"\n  [bold #facc15][!][/bold #facc15] [#fde68a]Batch kategori {start + 1}-{start + len(chunk_idx)} dilewati: {exc}[/#fde68a]"
                            )
                            chunk_ans = [None] * len(chunk_idx)
                        answers.extend(chunk_ans)
                        local_progress.update(local_task_id, advance=len(chunk_idx))
            ai_cats = {i: cat for i, cat in zip(picked, answers) if cat}
            if len(ai_cats) < len(picked):
                msg = f"{len(picked) - len(ai_cats)} item tidak dijawab AI, memakai kategori offline"
                if warnings_out is not None:
                    warnings_out.append(msg)
                else:
                    console.print(f"  [bold #facc15][!][/bold #facc15] [#fde68a]{msg}[/#fde68a]")

    pred_by_sent: dict[int, list[dict]] = {}
    offline_start = 0.60 if llm_provider else 0.15
    offline_span = 0.35 if llm_provider else 0.80
    n_found = len(found)

    ml_items: list[tuple[int, tuple[str, str, str]]] = []
    for i, f in enumerate(found):
        cat = ai_cats.get(i)
        if cat is None or cat == "Lainnya":
            words = [w.lower() for w in f["name"].split() if w.strip() and w != "+"]
            lower_name = " ".join(words)
            matched, exact, matched_kw = match_category_by_keyword_detail(lower_name, f["type"], categories)
            if not (matched and (exact or (matched_kw is not None and len(matched_kw.split()) >= 2))):
                ml_items.append((i, (lower_name, f["type"], f.get("sentence", ""))))

    ml_preds_map: dict[int, tuple[str, float]] = {}
    if ml_items:
        _set_prog(offline_start, f"{step_label} (batch ML {len(ml_items)} item)")
        batch_out = cat_ml.predict_batch([x[1] for x in ml_items])
        ml_preds_map = {orig_i: pred for (orig_i, _), pred in zip(ml_items, batch_out)}

    prog_step = max(1, n_found // 50)
    for i, f in enumerate(found):
        tx_type, name = f["type"], f["name"]
        total_tx += 1
        cat = ai_cats.get(i)
        if cat is None or cat == "Lainnya":
            offline = _classify_category_offline(
                name, tx_type, categories, cat_ml=cat_ml, sentence=f.get("sentence", ""),
                ml_pred=ml_preds_map.get(i),
            )
            # "Lainnya" dari AI tidak boleh menghapus kategori yang sudah dikenali offline
            cat = offline
        counts[cat] = counts.get(cat, 0) + 1
        type_counts[(tx_type, cat)] = type_counts.get((tx_type, cat), 0) + 1
        if cat == "Lainnya" and name not in uncategorized:
            uncategorized.append(name)
        pred_by_sent.setdefault(f["idx"], []).append({"type": tx_type, "name": name, "cat": cat})
        if (i + 1) % prog_step == 0 or i + 1 == n_found:
            _set_prog(offline_start + offline_span * ((i + 1) / max(1, n_found)), step_label)

    _set_prog(1.0, step_label)

    # Skor akurasi + classification report (precision/recall/f1/support) jika ada ground-truth 'categories'
    acc_total = 0
    acc_correct = 0
    err_salah_kat = 0
    err_salah_tipe = 0
    err_missed = 0
    acc_by_type: dict[tuple[str, str], list[int]] = {}
    acc_errors: list[dict] = []
    y_cat_true: list[str] = []
    y_cat_pred: list[str] = []
    for idx, item in enumerate(raw_test_data):
        gold_cats = item.get("categories")
        gold_labels = item.get("labels")
        if not isinstance(gold_cats, list) or not gold_cats or not isinstance(gold_labels, list):
            continue
        norm_tokens = [slang_1to1.get(t.lower(), t) for t in item["tokens"]]
        gold_items = _extract_tx_items(norm_tokens, gold_labels)
        if not gold_items:
            continue
        matched = _match_gold_to_pred(gold_items, gold_cats, pred_by_sent.get(idx, []))
        sent_text = " ".join(item["tokens"])
        for g_type, g_name, g_cat, p_type, p_cat in matched:
            g_cat_clean = str(g_cat).strip()
            p_cat_clean = p_cat.strip() if p_cat is not None else "(tidak terdeteksi)"
            g_key = f"{g_type}|{g_cat_clean}"
            p_key = f"{p_type or g_type}|{p_cat_clean}"
            y_cat_true.append(g_key)
            y_cat_pred.append(p_key)
            acc_total += 1
            stat = acc_by_type.setdefault((g_type, g_cat_clean), [0, 0])
            stat[1] += 1
            if p_type == g_type and p_cat is not None and p_cat_clean.lower() == g_cat_clean.lower():
                acc_correct += 1
                stat[0] += 1
            else:
                if p_type is None:
                    err_missed += 1
                    penyebab = "tidak_terdeteksi"
                elif p_type != g_type:
                    err_salah_tipe += 1
                    penyebab = "salah_tipe_crf"
                else:
                    err_salah_kat += 1
                    penyebab = "salah_kategori"
                acc_errors.append(
                    {
                        "kalimat": sent_text,
                        "tipe": g_type,
                        "item": g_name,
                        "seharusnya": g_cat_clean,
                        "prediksi": p_cat_clean,
                        "penyebab": penyebab,
                    }
                )

    has_gold = acc_total > 0
    acc_info: dict | None = None
    if has_gold:
        from sklearn.metrics import classification_report as sk_classification_report

        gold_label_keys = sorted(set(y_cat_true))
        cat_cls_report = sk_classification_report(
            y_cat_true,
            y_cat_pred,
            labels=gold_label_keys,
            digits=3,
            output_dict=True,
            zero_division=0,
        )
        per_cat_rows = []
        for k in sorted(gold_label_keys, key=lambda x: (-cat_cls_report[x]["support"], x.split("|", 1)[1], x.split("|", 1)[0])):
            tx_t, cat_n = k.split("|", 1)
            ok, tot = acc_by_type.get((tx_t, cat_n), [0, 0])
            m = cat_cls_report[k]
            per_cat_rows.append(
                {
                    "kategori": cat_n,
                    "tipe": tx_t,
                    "precision": round(float(m["precision"]), 4),
                    "recall": round(float(m["recall"]), 4),
                    "f1-score": round(float(m["f1-score"]), 4),
                    "support": int(m["support"]),
                    "benar": ok,
                    "total": tot,
                    "akurasi": round(ok / tot, 4) if tot else 0.0,
                }
            )
        macro_m = cat_cls_report.get("macro avg", {})
        weighted_m = cat_cls_report.get("weighted avg", {})
        pure_total = acc_correct + err_salah_kat
        acc_info = {
            "benar": acc_correct,
            "total": acc_total,
            "skor": round(acc_correct / acc_total, 4),
            "akurasi_murni": round(acc_correct / pure_total, 4) if pure_total else 0.0,
            "rincian_salah": {
                "salah_kategori": err_salah_kat,
                "salah_tipe_crf": err_salah_tipe,
                "tidak_terdeteksi": err_missed,
            },
            "macro_avg": {
                "precision": round(float(macro_m.get("precision", 0.0)), 4),
                "recall": round(float(macro_m.get("recall", 0.0)), 4),
                "f1-score": round(float(macro_m.get("f1-score", 0.0)), 4),
                "support": int(macro_m.get("support", acc_total)),
            },
            "weighted_avg": {
                "precision": round(float(weighted_m.get("precision", 0.0)), 4),
                "recall": round(float(weighted_m.get("recall", 0.0)), 4),
                "f1-score": round(float(weighted_m.get("f1-score", 0.0)), 4),
                "support": int(weighted_m.get("support", acc_total)),
            },
            "per_kategori": per_cat_rows,
            "salah": acc_errors[:50],
            "total_salah": len(acc_errors),
        }

    if total_tx == 0 and not has_gold:
        return None

    if out_stats is not None:
        out_stats["kategori"] = counts
        out_stats["kategori_detail"] = [
            {"kategori": cat_name, "tipe": tx_type, "jumlah": cnt}
            for (tx_type, cat_name), cnt in sorted(type_counts.items(), key=lambda x: (-x[1], x[0][1], x[0][0]))
        ]
        out_stats["belum_terkategori"] = uncategorized
        if acc_info is not None:
            out_stats["kategori_akurasi"] = acc_info

    categorized = total_tx - counts.get("Lainnya", 0)
    coverage = categorized / total_tx if total_tx else 0.0
    if not render:
        if render_out is not None:
            render_out.append({
                "test_name": test_name,
                "total_tx": total_tx,
                "type_counts": type_counts,
                "uncategorized": uncategorized,
                "has_gold": has_gold,
                "acc_info": acc_info,
                "acc_errors": acc_errors,
            })
        return acc_info["skor"] if acc_info is not None else coverage

    _render_category_report(
        test_name=test_name,
        total_tx=total_tx,
        type_counts=type_counts,
        uncategorized=uncategorized,
        has_gold=has_gold,
        acc_info=acc_info,
        acc_errors=acc_errors,
    )
    return acc_info["skor"] if acc_info is not None else coverage


def _render_category_report(
    test_name: str,
    total_tx: int,
    type_counts: dict[tuple[str, str], int],
    uncategorized: list[str],
    has_gold: bool,
    acc_info: dict | None,
    acc_errors: list[dict],
):
    """Tampilkan tabel hasil evaluasi kategori ke console."""

    tbl = Table(
        box=box.SIMPLE_HEAD,
        border_style="#166534",
        header_style="bold #86efac",
        pad_edge=False,
    )
    tbl.add_column("Kategori", style="bold #86efac", min_width=28)
    tbl.add_column("Jumlah", justify="right", min_width=8)
    tbl.add_column("Porsi", justify="right", min_width=9)

    for tx_type, cat_name in sorted(type_counts, key=lambda k: (-type_counts[k], k[1], k[0])):
        cnt = type_counts[(tx_type, cat_name)]
        style = "#facc15" if cat_name == "Lainnya" else "#f0fdf4"
        if tx_type == "income":
            prefix = "[#4ade80](+)[/#4ade80] "
        elif tx_type == "expense":
            prefix = "[#f87171](-)[/#f87171] "
        else:
            prefix = ""
        tbl.add_row(
            f"{prefix}{cat_name}",
            str(cnt),
            f"[{style}]{cnt / total_tx:.1%}[/{style}]" if total_tx else "0.0%",
        )

    tbl.add_section()
    tbl.add_row(
        "[bold #4ade80]total[/bold #4ade80]",
        f"[bold]{total_tx}[/bold]",
        "[bold #4ade80]100.0%[/bold #4ade80]" if total_tx else "0.0%",
    )

    console.print()
    console.print(
        Panel(
            tbl,
            title=f"[bold #22c55e]Evaluasi Kategori  •  {test_name}[/bold #22c55e]",
            title_align="left",
            border_style="#16a34a",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )
    if has_gold and acc_info is not None:
        def _score_color(val: float) -> str:
            return "#4ade80" if val >= 0.85 else ("#facc15" if val >= 0.70 else "#f87171")

        mtbl = Table(
            box=box.SIMPLE_HEAD,
            border_style="#166534",
            header_style="bold #86efac",
            pad_edge=False,
        )
        mtbl.add_column("Kategori", style="bold #86efac", min_width=28)
        mtbl.add_column("Precision", justify="right", min_width=10)
        mtbl.add_column("Recall", justify="right", min_width=10)
        mtbl.add_column("F1-Score", justify="right", min_width=10)
        mtbl.add_column("Support", justify="right", min_width=9)

        for r in acc_info["per_kategori"]:
            pfx = "[#4ade80](+)[/#4ade80] " if r["tipe"] == "income" else ("[#f87171](-)[/#f87171] " if r["tipe"] == "expense" else "")
            c = _score_color(r["f1-score"])
            mtbl.add_row(
                f"{pfx}{r['kategori']}",
                f"{r['precision']:.3f}",
                f"{r['recall']:.3f}",
                f"[{c}]{r['f1-score']:.3f}[/{c}]",
                str(r["support"]),
            )
        mtbl.add_section()
        ac_all = acc_info["skor"]
        mtbl.add_row(
            "[bold #4ade80]accuracy[/bold #4ade80]",
            "",
            "",
            f"[bold {_score_color(ac_all)}]{ac_all:.3f}[/bold {_score_color(ac_all)}]",
            str(acc_info["total"]),
        )
        for avg_key, avg_label in (("macro_avg", "macro avg"), ("weighted_avg", "weighted avg")):
            av = acc_info[avg_key]
            mtbl.add_row(
                f"[bold]{avg_label}[/bold]",
                f"{av['precision']:.3f}",
                f"{av['recall']:.3f}",
                f"[bold]{av['f1-score']:.3f}[/bold]",
                str(av["support"]),
            )
        console.print()
        console.print(
            Panel(
                mtbl,
                title=f"[bold #22c55e]Metrik Kategori  •  {test_name}  ({acc_info['benar']}/{acc_info['total']} benar)[/bold #22c55e]",
                title_align="left",
                border_style="#16a34a",
                box=box.ROUNDED,
                padding=(0, 2),
            )
        )
        rs = acc_info["rincian_salah"]
        pure_tot = acc_info["benar"] + rs["salah_kategori"]
        console.print(
            f"  [dim #9ca3af]Rincian salah ({acc_info['total_salah']}):[/dim #9ca3af] "
            f"[#facc15]{rs['salah_kategori']}[/#facc15] salah kategori  •  "
            f"[#f87171]{rs['salah_tipe_crf']}[/#f87171] salah tipe CRF (B-EXP↔B-INC)  •  "
            f"[#9ca3af]{rs['tidak_terdeteksi']}[/#9ca3af] tidak terdeteksi  "
            f"[dim #9ca3af](akurasi murni saat tipe benar: {acc_info['benar']}/{pure_tot} = {acc_info['akurasi_murni']:.1%})[/dim #9ca3af]"
        )
    if acc_errors:
        err_tbl = Table(box=box.SIMPLE_HEAD, border_style="#166534", header_style="bold #86efac", pad_edge=False)
        err_tbl.add_column("Item", min_width=16)
        err_tbl.add_column("Seharusnya", min_width=20)
        err_tbl.add_column("Prediksi", min_width=20)
        for err in acc_errors[:10]:
            pfx = "[#4ade80](+)[/#4ade80] " if err["tipe"] == "income" else "[#f87171](-)[/#f87171] "
            err_tbl.add_row(
                f"{pfx}{err['item']}",
                f"[#4ade80]{err['seharusnya']}[/#4ade80]",
                f"[#f87171]{err['prediksi']}[/#f87171]",
            )
        console.print()
        console.print(
            Panel(
                err_tbl,
                title=f"[bold #facc15]Contoh Salah Kategori ({min(10, len(acc_errors))}/{len(acc_errors)})[/bold #facc15]",
                title_align="left",
                border_style="#ca8a04",
                box=box.ROUNDED,
                padding=(0, 2),
            )
        )
    if uncategorized:
        console.print(
            f"  [bold #facc15]Belum terkategori ({len(uncategorized)} item unik):[/bold #facc15] "
            + ", ".join(uncategorized[:8])
        )


def list_test_files() -> list[Path]:
    if TEST_DIR.exists():
        def _natural_key(path: Path) -> list[int | str]:
            return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]

        files = sorted(TEST_DIR.glob("*.json"), key=_natural_key)
        if files:
            return files
    return [TEST_PATH] if TEST_PATH.exists() else []


def select_test_file() -> Path | None:
    """Pilih file test case dari data/test_cases/ menggunakan selection menu."""
    files = list_test_files()
    if not files:
        console.print("[bold #f87171][!] Tidak ada file test case ditemukan di data/test_cases/.[/bold #f87171]")
        return None
    if len(files) == 1:
        return files[0]

    labels_map = {
        "30_inc_70_exp.json": "30_inc_70_exp.json  (30% Pemasukan / 70% Pengeluaran)",
        "50_inc_50_exp.json": "50_inc_50_exp.json  (50% Pemasukan / 50% Pengeluaran)",
        "70_inc_30_exp.json": "70_inc_30_exp.json  (70% Pemasukan / 30% Pengeluaran)",
    }

    if not sys.stdin.isatty():
        console.print("\n[bold #86efac]Pilih file test case:[/bold #86efac]")
        for idx, p in enumerate(files, start=1):
            console.print(f"  [bold #22c55e][{idx}][/bold #22c55e] {labels_map.get(p.name, p.name)}")
        raw = input("Pilihan (1-3) > ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(files):
            return files[int(raw) - 1]
        for p in files:
            if raw == p.name:
                return p
        return files[0]

    choices = [questionary.Choice(title=labels_map.get(p.name, p.name), value=p) for p in files]
    console.print()
    q = questionary.select(
        "Pilih file test case untuk evaluasi:",
        choices=choices,
        style=GREEN_SELECT_STYLE,
        pointer="❯",
        instruction="(↑/↓ pilih, Enter konfirmasi)",
    )
    output = q.application.output
    orig_show = output.show_cursor
    output.show_cursor = output.hide_cursor
    output.hide_cursor()
    try:
        chosen = q.ask()
    finally:
        output.show_cursor = orig_show
        orig_show()
        output.flush()
    return chosen


def select_review_provider() -> str | None:
    """Pilih AI tambahan dari daftar model di .env untuk mengulas kalimat ragu."""
    env_choices = [questionary.Choice(title=label, value=spec) for spec, label in get_available_llm_choices()]
    env_choices.append(questionary.Choice(title="CRF saja (tanpa AI)", value="none"))
    q = questionary.select(
        "Pilih AI tambahan untuk kalimat ragu:",
        choices=env_choices,
        style=GREEN_SELECT_STYLE,
        pointer="❯",
        instruction="(↑/↓ pilih, Enter konfirmasi)",
    )
    output = q.application.output
    orig_show = output.show_cursor
    output.show_cursor = output.hide_cursor
    output.hide_cursor()
    try:
        chosen = q.ask()
    finally:
        output.show_cursor = orig_show
        orig_show()
        output.flush()
    return None if chosen in (None, "none") else chosen


def select_doubt_threshold() -> float:
    """Pilih ambang keyakinan CRF (95%, 90%, 85%, atau custom) untuk menentukan kalimat ragu."""
    q = questionary.select(
        "Pilih threshold keyakinan CRF (di bawah nilai ini dikirim ke AI):",
        choices=[
            questionary.Choice(title="95%", value=0.95),
            questionary.Choice(title="90%", value=0.90),
            questionary.Choice(title="85%", value=0.85),
            questionary.Choice(title="Custom (isi sendiri)", value="custom"),
        ],
        style=GREEN_SELECT_STYLE,
        pointer="❯",
        instruction="(↑/↓ pilih, Enter konfirmasi)",
    )
    output = q.application.output
    orig_show = output.show_cursor
    output.show_cursor = output.hide_cursor
    output.hide_cursor()
    try:
        chosen = q.ask()
    finally:
        output.show_cursor = orig_show
        orig_show()
        output.flush()

    if chosen == "custom":
        while True:
            raw = input("Masukkan threshold keyakinan (1-99, contoh 80) > ").strip().rstrip("%")
            if raw.isdigit() and 1 <= int(raw) <= 99:
                return int(raw) / 100.0
            try:
                val = float(raw.replace(",", "."))
                if 1 <= val <= 99:
                    return val / 100.0
                if 0 < val < 1:
                    return val
            except ValueError:
                pass
            console.print("[bold #facc15][!] Masukkan angka antara 1 sampai 99 (contoh: 80).[/bold #facc15]")
    return float(chosen) if isinstance(chosen, (int, float)) else DOUBT_THRESHOLD


def _review_doubtful_with_llm(
    raw_test_data: list[dict],
    slang_1to1: dict[str, str],
    y_test: list[list[str]],
    y_pred: list[list[str]],
    doubt_indices: list[int],
    confidences: list[float],
    labels: list[str],
    test_name: str,
    provider: str = "gemini",
    threshold: float = DOUBT_THRESHOLD,
    token_confidences: list[list[float]] | None = None,
    progress: Progress | None = None,
    task_id=None,
    warnings_out: list[str] | None = None,
) -> dict | None:
    """Kirim kumpulan kalimat ragu (< 90%) ke LLM terpilih secara batch tanpa training, lalu tampilkan perbandingan."""
    llm_label = get_active_llm_label(provider)
    if provider.startswith("ollama"):
        llm_short, batch_size = "Ollama", OLLAMA_BATCH_SIZE
    elif provider.startswith("openrouter"):
        llm_short, batch_size = "OpenRouter", OPENROUTER_BATCH_SIZE
    else:
        llm_short, batch_size = "Gemini", GEMINI_BATCH_SIZE
    doubt_tokens = [
        [slang_1to1.get(tok.lower(), tok) for tok in raw_test_data[i]["tokens"]]
        for i in doubt_indices
    ]

    llm_preds: list[list[str] | None] = []
    failed_batches = 0
    local_warnings: list[str] = warnings_out if warnings_out is not None else []

    def _run_review_batches(prog: Progress, tid, start_pct: float, span_pct: float):
        nonlocal failed_batches
        done_cnt = 0
        for start in range(0, len(doubt_tokens), batch_size):
            chunk = doubt_tokens[start : start + batch_size]
            prog.update(
                tid,
                description=f"CRF {done_cnt}/{len(doubt_indices)} ragu ke {llm_short}...",
                completed=start_pct + span_pct * (done_cnt / max(1, len(doubt_indices))),
            )
            try:
                batch_res = batch_label_with_llm(
                    chunk,
                    provider=provider,
                    drafts=[y_pred[i] for i in doubt_indices[start : start + batch_size]],
                    confidences=(
                        [token_confidences[i] for i in doubt_indices[start : start + batch_size]]
                        if token_confidences
                        else None
                    ),
                )
            except RuntimeError as exc:
                failed_batches += 1
                local_warnings.append(f"Batch {start + 1}-{start + len(chunk)} dilewati: {exc}")
                batch_res = [None] * len(chunk)
            llm_preds.extend(batch_res)
            done_cnt += len(chunk)
        prog.update(tid, completed=start_pct + span_pct)

    crf_report: dict = {}
    hybrid_report: dict = {}
    crf_cat_stats: dict = {"kategori": {}, "belum_terkategori": []}
    cat_stats: dict = {"kategori": {}, "belum_terkategori": []}
    hybrid_pred: list[list[str]] = []
    answered = 0
    changed_samples: list[tuple[float, str, list[str], list[str]]] = []

    def _finish_eval(prog: Progress, tid):
        nonlocal hybrid_pred, answered, crf_report, hybrid_report
        hybrid_pred = [list(p) for p in y_pred]
        answered = 0
        for idx, g_lbls in zip(doubt_indices, llm_preds):
            if g_lbls is None:
                continue
            answered += 1
            if g_lbls != y_pred[idx]:
                sent = " ".join(raw_test_data[idx]["tokens"])
                changed_samples.append((confidences[idx], sent, y_pred[idx], g_lbls))
            hybrid_pred[idx] = g_lbls
        if answered == 0:
            return False
        prog.update(tid, description="Menghitung metrik CRF & Hybrid...", completed=60)
        crf_report = metrics.flat_classification_report(
            y_test, y_pred, labels=labels, digits=3, output_dict=True
        )
        hybrid_report = metrics.flat_classification_report(
            y_test, hybrid_pred, labels=labels, digits=3, output_dict=True
        )
        evaluate_categories(
            raw_test_data,
            y_pred,
            test_name,
            out_stats=crf_cat_stats,
            render=False,
            progress=prog,
            task_id=tid,
            progress_start=62,
            progress_span=13,
            step_label="Menguji kategori CRF...",
            warnings_out=local_warnings,
        )
        evaluate_categories(
            raw_test_data,
            hybrid_pred,
            f"{test_name} • Hybrid {llm_short}",
            out_stats=cat_stats,
            render=False,
            llm_provider=provider,
            llm_indices=set(doubt_indices),
            progress=prog,
            task_id=tid,
            progress_start=75,
            progress_span=25,
            step_label=f"Menguji kategori Hybrid ({llm_short})...",
            warnings_out=local_warnings,
        )
        prog.update(tid, description="Testing selesai!", completed=100)
        return True

    if progress is not None and task_id is not None:
        _run_review_batches(progress, task_id, 25, 33)
        ok = _finish_eval(progress, task_id)
        progress.stop()
    else:
        console.print()
        with Progress(
            SpinnerColumn(style="#22c55e"),
            TextColumn("[bold #86efac]{task.description:<40}"),
            BarColumn(bar_width=28, style="#1f2937", complete_style="#22c55e", finished_style="#4ade80"),
            TextColumn("[bold #f0fdf4]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as local_progress:
            local_tid = local_progress.add_task(f"Mengirim {len(doubt_indices)} kalimat ke {llm_short}...", total=100)
            _run_review_batches(local_progress, local_tid, 0, 58)
            ok = _finish_eval(local_progress, local_tid)

    if warnings_out is None:
        for msg in local_warnings:
            console.print(f"\n  [bold #facc15][!][/bold #facc15] [#fde68a]{msg}[/#fde68a]")

    if not ok:
        console.print(f"\n  [bold #f87171][!][/bold #f87171] [#fca5a5]Tidak ada batch {llm_short} yang berhasil dijawab.[/#fca5a5]")
        return None

    fail_note = f", {failed_batches} batch gagal dilewati" if failed_batches else ""
    console.print(
        f"\n  [bold #4ade80]✔[/bold #4ade80] [#d1d5db]{llm_label} menjawab[/#d1d5db] "
        f"[bold #f0fdf4]{answered}/{len(doubt_indices)}[/bold #f0fdf4] kalimat ragu "
        f"[dim #9ca3af]({len(changed_samples)} dikoreksi, tidak disimpan/dilatih{fail_note})[/dim #9ca3af]"
    )

    def _pair(v1: float, v2: float, pct: bool = False) -> str:
        s1 = f"{v1:.1%}" if pct else f"{v1:.3f}"
        s2 = f"{v2:.1%}" if pct else f"{v2:.3f}"
        color = "#4ade80" if v2 > v1 else ("#f87171" if v2 < v1 else "#d1d5db")
        return f"[dim #9ca3af]{s1}[/dim #9ca3af] [dim]→[/dim] [{color}]{s2}[/{color}]"

    tbl = Table(
        box=box.SIMPLE_HEAD,
        border_style="#166534",
        header_style="bold #86efac",
        pad_edge=False,
    )
    tbl.add_column("Label", min_width=12)
    tbl.add_column("Precision", justify="right", min_width=14)
    tbl.add_column("Recall", justify="right", min_width=14)
    tbl.add_column("F1-Score", justify="right", min_width=14)
    tbl.add_column("Support", justify="right", min_width=7)

    for lbl in labels:
        r1 = crf_report.get(lbl, {})
        r2 = hybrid_report.get(lbl, {})
        style = LABEL_STYLES.get(lbl, "white")
        tbl.add_row(
            f"[{style}]{lbl}[/{style}]",
            _pair(r1.get("precision", 0.0), r2.get("precision", 0.0)),
            _pair(r1.get("recall", 0.0), r2.get("recall", 0.0)),
            _pair(r1.get("f1-score", 0.0), r2.get("f1-score", 0.0)),
            str(int(r1.get("support", 0))),
        )

    tbl.add_section()
    total_sup = int(crf_report.get("weighted avg", {}).get("support", 0))
    tbl.add_row(
        "[bold #4ade80]accuracy[/bold #4ade80]",
        "",
        "",
        _pair(crf_report.get("accuracy", 0.0), hybrid_report.get("accuracy", 0.0)),
        str(total_sup),
    )
    for avg_key in ("macro avg", "weighted avg"):
        r1 = crf_report.get(avg_key, {})
        r2 = hybrid_report.get(avg_key, {})
        tbl.add_row(
            f"[#86efac]{avg_key}[/#86efac]",
            _pair(r1.get("precision", 0.0), r2.get("precision", 0.0)),
            _pair(r1.get("recall", 0.0), r2.get("recall", 0.0)),
            _pair(r1.get("f1-score", 0.0), r2.get("f1-score", 0.0)),
            str(int(r1.get("support", 0))),
        )

    console.print()
    console.print(
        Panel(
            tbl,
            title=f"[bold #22c55e]Evaluasi Model  •  {test_name}  (CRF → CRF + {llm_short})[/bold #22c55e]",
            title_align="left",
            border_style="#16a34a",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )

    c1, c2 = crf_cat_stats["kategori"], cat_stats["kategori"]
    d1 = {(row["tipe"], row["kategori"]): row["jumlah"] for row in crf_cat_stats.get("kategori_detail", [])}
    d2 = {(row["tipe"], row["kategori"]): row["jumlah"] for row in cat_stats.get("kategori_detail", [])}
    a1 = crf_cat_stats.get("kategori_akurasi")
    a2 = cat_stats.get("kategori_akurasi")
    has_gold = bool(a1 and a2)
    am1 = {(r["tipe"], r["kategori"]): r for r in (a1 or {}).get("per_kategori", [])}
    am2 = {(r["tipe"], r["kategori"]): r for r in (a2 or {}).get("per_kategori", [])}
    t1, t2 = sum(c1.values()), sum(c2.values())
    all_pairs = sorted(set(d1) | set(d2) | (set(am2) if has_gold else set()), key=lambda k: (-d2.get(k, 0), k[1], k[0]))
    cat_tbl = Table(
        box=box.SIMPLE_HEAD,
        border_style="#166534",
        header_style="bold #86efac",
        pad_edge=False,
    )
    cat_tbl.add_column("Kategori", style="bold #86efac", min_width=28)
    cat_tbl.add_column("Jumlah (CRF → AI)", justify="right", min_width=18)
    cat_tbl.add_column("Porsi (CRF → AI)", justify="right", min_width=18)
    if has_gold:
        cat_tbl.add_column("Akurasi (CRF → AI)", justify="right", min_width=20)
    for tx_type, cat_name in all_pairs:
        n1, n2 = d1.get((tx_type, cat_name), 0), d2.get((tx_type, cat_name), 0)
        p1, p2 = (n1 / t1 if t1 else 0.0), (n2 / t2 if t2 else 0.0)
        if tx_type == "income":
            prefix = "[#4ade80](+)[/#4ade80] "
        elif tx_type == "expense":
            prefix = "[#f87171](-)[/#f87171] "
        else:
            prefix = ""
        row = [f"{prefix}{cat_name}", f"[dim #9ca3af]{n1}[/dim #9ca3af] [dim]→[/dim] [#f0fdf4]{n2}[/#f0fdf4]", _pair(p1, p2, pct=True)]
        if has_gold:
            r1, r2 = am1.get((tx_type, cat_name)), am2.get((tx_type, cat_name))
            if r1 or r2:
                ac1 = (r1 or {}).get("akurasi", 0.0)
                ac2 = (r2 or {}).get("akurasi", 0.0)
                row.append(_pair(ac1, ac2, pct=True))
            else:
                row.append("[dim]-[/dim]")
        cat_tbl.add_row(*row)
    cat_tbl.add_section()
    if has_gold and a1 and a2:
        cat_tbl.add_row(
            "[bold #4ade80]total[/bold #4ade80]",
            f"[dim #9ca3af]{t1}[/dim #9ca3af] [dim]→[/dim] [bold #f0fdf4]{t2}[/bold #f0fdf4]",
            "[bold #4ade80]100.0%[/bold #4ade80]" if t2 else "0.0%",
            _pair(a1["skor"], a2["skor"], pct=True),
        )
    else:
        cat_tbl.add_row(
            "[bold #4ade80]total[/bold #4ade80]",
            f"[dim #9ca3af]{t1}[/dim #9ca3af] [dim]→[/dim] [bold #f0fdf4]{t2}[/bold #f0fdf4]",
            "[bold #4ade80]100.0%[/bold #4ade80]" if t2 else "0.0%",
        )
    console.print()
    console.print(
        Panel(
            cat_tbl,
            title=f"[bold #22c55e]Evaluasi Kategori  •  {test_name}  (CRF → CRF + {llm_short})[/bold #22c55e]",
            title_align="left",
            border_style="#16a34a",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )
    if has_gold and a1 and a2:
        mtbl = Table(
            box=box.SIMPLE_HEAD,
            border_style="#166534",
            header_style="bold #86efac",
            pad_edge=False,
        )
        mtbl.add_column("Kategori", style="bold #86efac", min_width=28)
        mtbl.add_column("Precision (CRF → AI)", justify="right", min_width=19)
        mtbl.add_column("Recall (CRF → AI)", justify="right", min_width=19)
        mtbl.add_column("F1-Score (CRF → AI)", justify="right", min_width=19)
        mtbl.add_column("Support", justify="right", min_width=8)
        for tx_type, cat_name in sorted(set(am1) | set(am2), key=lambda k: (-(am2.get(k) or am1.get(k) or {}).get("support", 0), k[1], k[0])):
            r1 = am1.get((tx_type, cat_name), {})
            r2 = am2.get((tx_type, cat_name), {})
            pfx = "[#4ade80](+)[/#4ade80] " if tx_type == "income" else ("[#f87171](-)[/#f87171] " if tx_type == "expense" else "")
            mtbl.add_row(
                f"{pfx}{cat_name}",
                _pair(r1.get("precision", 0.0), r2.get("precision", 0.0)),
                _pair(r1.get("recall", 0.0), r2.get("recall", 0.0)),
                _pair(r1.get("f1-score", 0.0), r2.get("f1-score", 0.0)),
                str(r2.get("support", r1.get("support", 0))),
            )
        mtbl.add_section()
        mtbl.add_row(
            "[bold #4ade80]accuracy[/bold #4ade80]",
            "",
            "",
            _pair(a1["skor"], a2["skor"]),
            str(a2["total"]),
        )
        for avg_key, avg_label in (("macro_avg", "macro avg"), ("weighted_avg", "weighted avg")):
            av1, av2 = a1[avg_key], a2[avg_key]
            mtbl.add_row(
                f"[bold]{avg_label}[/bold]",
                _pair(av1["precision"], av2["precision"]),
                _pair(av1["recall"], av2["recall"]),
                _pair(av1["f1-score"], av2["f1-score"]),
                str(av2["support"]),
            )
        console.print()
        console.print(
            Panel(
                mtbl,
                title=f"[bold #22c55e]Metrik Kategori  •  {test_name}  (CRF → CRF + {llm_short})[/bold #22c55e]",
                title_align="left",
                border_style="#16a34a",
                box=box.ROUNDED,
                padding=(0, 2),
            )
        )
        rs1, rs2 = a1.get("rincian_salah", {}), a2.get("rincian_salah", {})
        if rs1 and rs2:
            console.print(
                f"  [dim #9ca3af]Rincian salah (CRF → AI):[/dim #9ca3af] "
                f"kategori [#facc15]{rs1.get('salah_kategori',0)}→{rs2.get('salah_kategori',0)}[/#facc15]  •  "
                f"tipe CRF [#f87171]{rs1.get('salah_tipe_crf',0)}→{rs2.get('salah_tipe_crf',0)}[/#f87171]  •  "
                f"tidak terdeteksi [#9ca3af]{rs1.get('tidak_terdeteksi',0)}→{rs2.get('tidak_terdeteksi',0)}[/#9ca3af]  "
                f"[dim #9ca3af](akurasi murni: {a1.get('akurasi_murni',0):.1%}→{a2.get('akurasi_murni',0):.1%})[/dim #9ca3af]"
            )

    koreksi_rows = [
        {
            "conf": round(conf, 3),
            "kalimat": sent,
            "perubahan": ", ".join(
                f"{tok}: {c}→{g}" for tok, c, g in zip(sent.split(), crf_l, gem_l) if c != g
            ),
        }
        for conf, sent, crf_l, gem_l in changed_samples[:30]
    ]
    safe_provider = provider.replace(":", "_").replace(".", "_").replace("-", "_")
    hybrid_extra = {
        "ai_label": llm_label,
        "threshold": threshold,
        "doubt_count": len(doubt_indices),
        "answered_count": answered,
        "corrected_count": len(changed_samples),
        "crf_report": crf_report,
        "crf_kategori": crf_cat_stats["kategori"],
        "kategori_detail": cat_stats.get("kategori_detail", []),
        "crf_kategori_detail": crf_cat_stats.get("kategori_detail", []),
        "koreksi": koreksi_rows,
    }
    if a2:
        hybrid_extra["kategori_akurasi"] = a2
    if a1:
        hybrid_extra["crf_kategori_akurasi"] = a1
    hybrid_path = save_html_report(
        test_name=f"{Path(test_name).stem}_hybrid_{safe_provider}{Path(test_name).suffix}",
        kalimat=len(y_test),
        report=hybrid_report,
        kategori=cat_stats["kategori"],
        belum_terkategori=cat_stats["belum_terkategori"],
        extra=hybrid_extra,
    )
    if hybrid_path is not None:
        console.print(
            f"  [bold #4ade80]✔[/bold #4ade80] [#d1d5db]Laporan HTML Hybrid:[/#d1d5db] [#86efac]{hybrid_path.relative_to(BASE_DIR)}[/#86efac]"
        )

    if changed_samples:
        sample_tbl = Table(box=box.SIMPLE_HEAD, border_style="#166534", header_style="bold #86efac", pad_edge=False)
        sample_tbl.add_column("Conf", justify="right", min_width=5)
        sample_tbl.add_column("Kalimat", min_width=24)
        sample_tbl.add_column(f"CRF → {llm_short} (hanya yang berubah)", min_width=28)
        for conf, sent, crf_l, gem_l in changed_samples[:10]:
            diffs = [
                f"{tok}: {c}→{g}"
                for tok, c, g in zip(sent.split(), crf_l, gem_l)
                if c != g
            ]
            sample_tbl.add_row(f"{conf:.0%}", sent, ", ".join(diffs[:6]))
        console.print()
        console.print(
            Panel(
                sample_tbl,
                title=f"[bold #22c55e]Contoh Koreksi {llm_short} ({min(10, len(changed_samples))}/{len(changed_samples)})[/bold #22c55e]",
                title_align="left",
                border_style="#16a34a",
                box=box.ROUNDED,
                padding=(0, 2),
            )
        )
    return hybrid_report


def evaluate_model(
    crf: sklearn_crfsuite.CRF | None = None,
    raw_count: int | None = None,
    learned_count: int | None = None,
    test_path: Path | None = None,
    review_provider: str | None = None,
) -> dict | None:
    """Evaluasi model CRF dan cakupan kategori pada file test case terpilih tanpa training ulang."""
    if crf is None:
        if not MODEL_PATH.exists():
            console.print("[bold #f87171][!] Model belum ditemukan. Jalankan `quicklog train` terlebih dahulu.[/bold #f87171]")
            return None
        crf = joblib.load(MODEL_PATH)

    target_test = test_path or select_test_file()
    if target_test is None or not target_test.exists():
        return None

    chosen_provider = review_provider
    if chosen_provider is None and sys.stdin.isatty() and raw_count is None:
        chosen_provider = select_review_provider()

    threshold = DOUBT_THRESHOLD
    is_ai = bool(chosen_provider) and (
        chosen_provider.startswith("gemini")
        or chosen_provider.startswith("openrouter")
        or chosen_provider.startswith("ollama")
    )
    if is_ai and sys.stdin.isatty() and raw_count is None and review_provider is None:
        threshold = select_doubt_threshold()

    with open(target_test, "r", encoding="utf-8") as f:
        raw_test_data = json.load(f)

    labels = list(crf.classes_)
    warnings_out: list[str] = []
    cat_stats: dict = {"kategori": {}, "belum_terkategori": []}
    cat_render_out: list[dict] = []
    report: dict | None = None
    hybrid_report: dict | None = None
    used_hybrid = False

    console.print()
    with Progress(
        SpinnerColumn(style="#22c55e"),
        TextColumn("[bold #86efac]{task.description:<40}"),
        BarColumn(bar_width=28, style="#1f2937", complete_style="#22c55e", finished_style="#4ade80"),
        TextColumn("[bold #f0fdf4]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Memuat data uji...", total=100)
        X_test, y_test = load_dataset(
            target_test,
            normalize_slang=True,
            progress_callback=lambda done, tot: progress.update(
                task_id, completed=int(10 * done / max(1, tot))
            ),
        )
        progress.update(task_id, description="Memprediksi label CRF...", completed=12)
        slang_1to1 = _load_single_token_slang()
        raw_preds = crf.predict(X_test)
        marginals_all = crf.predict_marginals(X_test)

        y_pred: list[list[str]] = []
        confidences: list[float] = []
        token_confidences: list[list[float]] = []
        for item, pred, marginals in zip(raw_test_data, raw_preds, marginals_all):
            norm_toks = [slang_1to1.get(t.lower(), t) for t in item["tokens"]]
            fixed = strip_leading_fillers(norm_toks, pred)
            y_pred.append(fixed)
            token_conf = [m.get(lbl, 0.0) for m, lbl in zip(marginals, fixed)]
            token_confidences.append(token_conf)
            confidences.append(min(token_conf, default=0.0))

        doubt_indices = [i for i, c in enumerate(confidences) if c < threshold]
        progress.update(task_id, description="Menghitung metrik CRF...", completed=25)

        if doubt_indices and is_ai and chosen_provider is not None:
            used_hybrid = True
            hybrid_report = _review_doubtful_with_llm(
                raw_test_data=raw_test_data,
                slang_1to1=slang_1to1,
                y_test=y_test,
                y_pred=y_pred,
                doubt_indices=doubt_indices,
                confidences=confidences,
                labels=labels,
                test_name=target_test.name,
                provider=chosen_provider,
                threshold=threshold,
                token_confidences=token_confidences,
                progress=progress,
                task_id=task_id,
                warnings_out=warnings_out,
            )
        else:
            report = metrics.flat_classification_report(
                y_test, y_pred, labels=labels, digits=3, output_dict=True
            )
            evaluate_categories(
                raw_test_data,
                y_pred,
                target_test.name,
                out_stats=cat_stats,
                render=False,
                progress=progress,
                task_id=task_id,
                progress_start=35,
                progress_span=65,
                step_label="Menguji kategori offline...",
                warnings_out=warnings_out,
                render_out=cat_render_out,
            )
            progress.update(task_id, description="Testing selesai!", completed=100)

    if used_hybrid and chosen_provider is not None:
        for msg in warnings_out:
            console.print(f"\n  [bold #facc15][!][/bold #facc15] [#fde68a]{msg}[/#fde68a]")
        if hybrid_report is not None:
            return hybrid_report
        report = metrics.flat_classification_report(
            y_test, y_pred, labels=labels, digits=3, output_dict=True
        )
        evaluate_categories(
            raw_test_data,
            y_pred,
            target_test.name,
            out_stats=cat_stats,
            render=False,
            render_out=cat_render_out,
        )

    for msg in warnings_out:
        console.print(f"\n  [bold #facc15][!][/bold #facc15] [#fde68a]{msg}[/#fde68a]")

    assert report is not None
    _render_report(
        report,
        labels,
        target_test.name,
        len(X_test),
        raw_count=raw_count,
        learned_count=learned_count,
    )
    for payload in cat_render_out:
        _render_category_report(**payload)
    crf_extra: dict = {"kategori_detail": cat_stats.get("kategori_detail", [])}
    if cat_stats.get("kategori_akurasi"):
        crf_extra["kategori_akurasi"] = cat_stats["kategori_akurasi"]
    report_path = save_html_report(
        test_name=target_test.name,
        kalimat=len(X_test),
        report=report,
        kategori=cat_stats["kategori"],
        belum_terkategori=cat_stats["belum_terkategori"],
        extra=crf_extra,
    )
    if report_path is not None:
        console.print(
            f"  [bold #4ade80]✔[/bold #4ade80] [#d1d5db]Laporan HTML:[/#d1d5db] [#86efac]{report_path.relative_to(BASE_DIR)}[/#86efac]"
        )
    return report


def train_and_save(verbose: bool = True) -> sklearn_crfsuite.CRF:
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.1,
        c2=0.1,
        max_iterations=100,
        all_possible_transitions=True,
    )

    if not verbose:
        X_train, y_train = load_dataset(TRAIN_PATH)
        if LEARNED_PATH.exists():
            X_learned, y_learned = load_dataset(LEARNED_PATH)
            X_train.extend(X_learned)
            y_train.extend(y_learned)
        X_aug, y_aug = augmented_data()
        crf.fit(X_train + X_aug, y_train + y_aug)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(crf, MODEL_PATH)
        train_and_save_intent_model()
        return crf

    console.print()
    with Progress(
        SpinnerColumn(style="#22c55e"),
        TextColumn("[bold #86efac]{task.description:<36}"),
        BarColumn(bar_width=32, style="#1f2937", complete_style="#22c55e", finished_style="#4ade80"),
        TextColumn("[bold #f0fdf4]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Memuat dataset latih...", total=100)

        X_train, y_train = load_dataset(
            TRAIN_PATH,
            progress_callback=lambda done, tot: progress.update(
                task_id, completed=int(20 * done / max(tot, 1))
            ),
        )
        raw_count = len(X_train)
        learned_count = 0

        if LEARNED_PATH.exists():
            progress.update(task_id, description="Memuat data learned...", completed=20)
            X_learned, y_learned = load_dataset(
                LEARNED_PATH,
                progress_callback=lambda done, tot: progress.update(
                    task_id, completed=20 + int(5 * done / max(tot, 1))
                ),
            )
            learned_count = len(X_learned)
            X_train.extend(X_learned)
            y_train.extend(y_learned)
        else:
            progress.update(task_id, completed=25)

        X_aug, y_aug = augmented_data()
        X_train.extend(X_aug)
        y_train.extend(y_aug)

        progress.update(
            task_id,
            description=f"Melatih model CRF ({len(X_train)} kalimat)...",
            completed=25,
        )

        fit_done = threading.Event()
        fit_error: list[BaseException] = []

        def _fit_worker():
            try:
                crf.fit(X_train, y_train)
            except BaseException as exc:  # noqa: BLE001
                fit_error.append(exc)
            finally:
                fit_done.set()

        worker = threading.Thread(target=_fit_worker, daemon=True)
        worker.start()

        current = 25.0
        while not fit_done.wait(timeout=0.25):
            if current < 78.0:
                current = min(78.0, current + (78.0 - current) * 0.08 + 0.35)
                progress.update(task_id, completed=int(current))

        if fit_error:
            raise fit_error[0]

        progress.update(task_id, description="Menyimpan model CRF...", completed=80)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(crf, MODEL_PATH)

        progress.update(task_id, description="Melatih model Intent...", completed=90)
        train_and_save_intent_model()
        progress.update(task_id, description="Training selesai!", completed=100)

    evaluate_model(crf, raw_count=raw_count, learned_count=learned_count)
    return crf


def main():
    train_and_save(verbose=True)


if __name__ == "__main__":
    main()