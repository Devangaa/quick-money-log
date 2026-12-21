import difflib
import json
import os
import re
import sys
from pathlib import Path

import joblib
import questionary
from questionary import Style
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from features import is_amount_like, sent2features
from llm_helper import VALID_LABELS, correct_with_llm, get_active_llm_label
from train import BASE_DIR, LEARNED_PATH, MODEL_PATH, TRAIN_PATH, train_and_save

SLANG_PATH = BASE_DIR / "data" / "slang_map.json"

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


def tokenize(text: str) -> list[str]:
    """Pisah berdasarkan spasi, abaikan tanda baca di tepi kata, lalu normalkan slang."""
    raw_tokens = text.strip().split()
    cleaned = [tok.strip(",;.") for tok in raw_tokens if tok.strip(",;.")]
    return normalize_tokens(cleaned)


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


def group_entities(tokens: list[str], labels: list[str]) -> list[dict]:
    transactions = []
    current_type = None
    current_name_parts = []

    for tok, lbl in zip(tokens, labels):
        if lbl in ("B-EXP", "B-INC"):
            current_type = "expense" if lbl == "B-EXP" else "income"
            current_name_parts = [tok]
        elif lbl in ("I-EXP", "I-INC") and current_type:
            current_name_parts.append(tok)
        elif lbl == "B-AMT" and current_name_parts:
            transactions.append({
                "type": current_type,
                "name": " ".join(current_name_parts),
                "amount": parse_amount(tok),
            })
            current_type = None
            current_name_parts = []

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
            status = "updated"
            break
    else:
        data.append({"tokens": tokens, "labels": labels})

    LEARNED_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LEARNED_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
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
        with open(SLANG_PATH, "w", encoding="utf-8") as f:
            json.dump(SLANG_MAP, f, ensure_ascii=False, indent=2)
    return added_pairs


def render_header(notice: str | None = None):
    """Bersihkan layar dan tampilkan header agent hijau ala terminal modern."""
    if sys.stdin.isatty():
        if os.name == "nt":
            os.system("cls")
        else:
            console.clear()
        console.print()

    title = Text()
    title.append("● ", style="bold #22c55e")
    title.append("Quick-Log Finance Agent", style="bold #dcfce7")
    title.append("  •  CRF + Ollama + Gemini", style="#86efac")

    row = Table.grid(expand=True)
    row.add_column(justify="left", style="#e5e7eb")
    row.add_column(justify="right", no_wrap=True)

    cmds = Text()
    cmds.append("latih", style="bold #4ade80")
    cmds.append(": evaluasi  •  ", style="#9ca3af")
    cmds.append("keluar", style="bold #4ade80")
    cmds.append(": tutup", style="#9ca3af")

    row.add_row("Ketik transaksi (mis. beli bakso 15rb)", cmds)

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

    items = group_entities(tokens, labels)
    summary_lines = []
    if not items:
        summary_lines.append("[dim #9ca3af](tidak ada transaksi terdeteksi)[/dim #9ca3af]")
    else:
        for item in items:
            is_inc = item["type"] == "income"
            badge = "[bold #4ade80][+] Pemasukan  [/bold #4ade80]" if is_inc else "[bold #f87171][-] Pengeluaran[/bold #f87171]"
            amount_str = f"Rp{item['amount']:,}".replace(",", ".")
            amt_color = "#4ade80" if is_inc else "#facc15"
            summary_lines.append(f"{badge}  [bold #f0fdf4]{item['name']:<22}[/bold #f0fdf4] [{amt_color}]{amount_str}[/{amt_color}]")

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
    result = questionary.select(
        prompt,
        choices=choices,
        style=GREEN_SELECT_STYLE,
        pointer="❯",
        instruction="(↑/↓ pilih, Enter konfirmasi)",
    ).ask()
    return result if result is not None else options[-1][0]


def _run_llm_correction(tokens: list[str], provider: str) -> tuple[list[str], list[str]] | None:
    label = get_active_llm_label(provider)
    while True:
        with console.status(f"[bold #22c55e]Menghubungi {label}...[/bold #22c55e]", spinner="dots"):
            try:
                ai_tokens, ai_labels = correct_with_llm(tokens, provider=provider)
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
    print_prediction(ai_tokens, ai_labels, title=f"Hasil Koreksi {label}")
    return ai_tokens, ai_labels


def prompt_feedback(tokens: list[str], pred_labels: list[str], crf) -> tuple[object, str | None]:
    """Alur feedback dengan pilihan Ollama, Gemini (termasuk revisi ulang), atau manual."""
    ollama_label = get_active_llm_label("ollama")
    gemini_label = get_active_llm_label("gemini")

    choice = select_option(
        "Apakah hasil prediksi sudah benar?",
        [
            ("save", "Ya, simpan & latih ulang model CRF"),
            ("ollama", f"Koreksi pakai {ollama_label}"),
            ("gemini", f"Koreksi pakai {gemini_label}"),
            ("manual", "Koreksi label secara manual"),
            ("skip", "Lewati"),
        ],
    )

    tokens_to_save = tokens
    labels_to_save = pred_labels
    new_slang_pairs: list[str] = []

    if choice == "save":
        pass
    elif choice == "ollama":
        res = _run_llm_correction(tokens, "ollama")
        if res is None:
            return crf, "Koreksi Ollama dibatalkan."
        ai_tokens, ai_labels = res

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
            ai_tokens, ai_labels = res_gem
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
        ai_tokens, ai_labels = res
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
        console.print(f"\n[bold #86efac]Token ({len(tokens)}):[/bold #86efac] {' '.join(tokens)}")
        console.print(f"[dim]Label valid: {', '.join(sorted(VALID_LABELS))}[/dim]")
        raw_labels = input(f"Masukkan {len(tokens)} label (pisahkan spasi, Enter=batal) > ").strip()
        if not raw_labels:
            return crf, "Koreksi manual dibatalkan."

        corrected = raw_labels.split()
        if len(corrected) != len(tokens):
            return crf, f"[!] Jumlah label tidak cocok ({len(corrected)} vs {len(tokens)} token)."
        invalid = [lbl for lbl in corrected if lbl not in VALID_LABELS]
        if invalid:
            return crf, f"[!] Label tidak dikenal: {', '.join(invalid)}."
        labels_to_save = corrected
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

    slang_note = f" | Slang baru: {', '.join(new_slang_pairs)}" if new_slang_pairs else ""
    if status == "updated":
        return crf, f"✔ Label diperbarui di {LEARNED_PATH.name} & model dilatih ulang{slang_note}"
    return crf, f"✔ Tersimpan ke {LEARNED_PATH.name} & model dilatih ulang{slang_note}"


def main():
    if not MODEL_PATH.exists():
        crf = train_and_save(verbose=False)
    else:
        crf = joblib.load(MODEL_PATH)

    notice = None
    while True:
        render_header(notice)
        notice = None

        text = console.input("[bold #22c55e]Catat >[/bold #22c55e] ").strip()
        if not text:
            continue
        if text.lower() in ("exit", "keluar", "quit"):
            console.print("\n[bold #4ade80]Sampai jumpa![/bold #4ade80]")
            break
        if text.lower() in ("latih", "retrain"):
            console.print()
            crf = train_and_save(verbose=True)
            input("\nTekan Enter untuk kembali...")
            notice = "✔ Evaluasi & pelatihan ulang selesai."
            continue

        tokens = tokenize(text)
        features = sent2features(tokens)
        pred_labels = crf.predict_single(features)

        console.print()
        print_prediction(tokens, pred_labels, title="Hasil Prediksi CRF")
        crf, notice = prompt_feedback(tokens, pred_labels, crf)


def entrypoint():
    arg = sys.argv[1].lower() if len(sys.argv) > 1 else "start"
    if arg == "start":
        main()
    elif arg == "train":
        train_and_save(verbose=True)
    else:
        console.print("[bold #facc15]Pemakaian:[/bold #facc15] quicklog [start | train]")


if __name__ == "__main__":
    entrypoint()
