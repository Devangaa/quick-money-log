import difflib
import json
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
) -> str:
    cat_map = categories.get(tx_type, {})
    words = [w.lower() for w in name.split() if w.strip() and w != "+"]
    lower_name = " ".join(words)
    word_set = set(words)
    for cat_name, keywords in cat_map.items():
        for kw in keywords:
            kw_l = kw.lower()
            if (" " in kw_l and kw_l in lower_name) or kw_l in word_set:
                return cat_name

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

    if cat_ml is not None:
        ml_cat, ml_prob = cat_ml.predict(lower_name, tx_type)
        if ml_prob >= CATEGORY_CONFIDENCE_THRESHOLD:
            return ml_cat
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


def evaluate_categories(
    raw_test_data: list[dict],
    y_pred: list[list[str]],
    test_name: str,
    out_stats: dict | None = None,
) -> float | None:
    """Evaluasi cakupan kategori pada seluruh transaksi hasil prediksi di test_cases.json."""
    if not CATEGORIES_PATH.exists() or not raw_test_data:
        return None

    with open(CATEGORIES_PATH, "r", encoding="utf-8") as f:
        categories = json.load(f)

    cat_ml = CategoryMLClassifier(categories)
    counts: dict[str, int] = {}
    uncategorized: list[str] = []
    total_tx = 0
    slang_1to1 = _load_single_token_slang()

    for item, pred_labels in zip(raw_test_data, y_pred):
        norm_tokens = [slang_1to1.get(t.lower(), t) for t in item["tokens"]]
        for tx_type, name in _extract_tx_items(norm_tokens, pred_labels):
            total_tx += 1
            cat = _classify_category_offline(name, tx_type, categories, cat_ml=cat_ml)
            counts[cat] = counts.get(cat, 0) + 1
            if cat == "Lainnya" and name not in uncategorized:
                uncategorized.append(name)

    if total_tx == 0:
        return None

    if out_stats is not None:
        out_stats["kategori"] = counts
        out_stats["belum_terkategori"] = uncategorized

    tbl = Table(
        box=box.SIMPLE_HEAD,
        border_style="#166534",
        header_style="bold #86efac",
        pad_edge=False,
    )
    tbl.add_column("Kategori", style="bold #86efac", min_width=24)
    tbl.add_column("Jumlah", justify="right", min_width=8)
    tbl.add_column("Porsi", justify="right", min_width=9)

    for cat_name, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        style = "#facc15" if cat_name == "Lainnya" else "#f0fdf4"
        tbl.add_row(cat_name, str(cnt), f"[{style}]{cnt / total_tx:.1%}[/{style}]")

    categorized = total_tx - counts.get("Lainnya", 0)
    coverage = categorized / total_tx
    tbl.add_section()
    tbl.add_row(
        "[bold #4ade80]terkategori[/bold #4ade80]",
        f"{categorized}/{total_tx}",
        f"[bold #4ade80]{coverage:.3f}[/bold #4ade80]",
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
    if uncategorized:
        console.print(
            f"  [bold #facc15]Belum terkategori ({len(uncategorized)} item unik):[/bold #facc15] "
            + ", ".join(uncategorized[:8])
        )
    return coverage


def list_test_files() -> list[Path]:
    if TEST_DIR.exists():
        files = sorted(TEST_DIR.glob("*.json"))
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


def evaluate_model(
    crf: sklearn_crfsuite.CRF | None = None,
    raw_count: int | None = None,
    learned_count: int | None = None,
    test_path: Path | None = None,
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

    with open(target_test, "r", encoding="utf-8") as f:
        raw_test_data = json.load(f)

    X_test, y_test = load_dataset(target_test, normalize_slang=True)
    slang_1to1 = _load_single_token_slang()
    y_pred = [
        strip_leading_fillers([slang_1to1.get(t.lower(), t) for t in item["tokens"]], pred)
        for item, pred in zip(raw_test_data, crf.predict(X_test))
    ]
    labels = list(crf.classes_)
    report = metrics.flat_classification_report(
        y_test, y_pred, labels=labels, digits=3, output_dict=True
    )
    _render_report(
        report,
        labels,
        target_test.name,
        len(X_test),
        raw_count=raw_count,
        learned_count=learned_count,
    )
    cat_stats: dict = {"kategori": {}, "belum_terkategori": []}
    evaluate_categories(raw_test_data, y_pred, target_test.name, out_stats=cat_stats)
    report_path = save_html_report(
        test_name=target_test.name,
        kalimat=len(X_test),
        report=report,
        kategori=cat_stats["kategori"],
        belum_terkategori=cat_stats["belum_terkategori"],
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
        crf.fit(X_train, y_train)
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
