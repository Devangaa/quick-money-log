import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

from features import is_amount_like, strip_leading_exp_fillers

BASE_DIR = Path(__file__).resolve().parent.parent
VALID_LABELS = {"O", "B-EXP", "I-EXP", "B-INC", "I-INC", "B-AMT"}

CORRECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "is_transaction": {"type": "boolean"},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "word": {"type": "string"},
                    "label": {"type": "string", "enum": sorted(VALID_LABELS)},
                },
                "required": ["word", "label"],
            },
        },
    },
    "required": ["is_transaction", "items"],
}

SYSTEM_PROMPT = """Kamu adalah mesin pelabel token BIO, koreksi typo ringan, dan verifikasi transaksi untuk aplikasi pencatatan keuangan bahasa Indonesia.

=== FORMAT OUTPUT (WAJIB) ===
Kembalikan HANYA JSON valid:
{"is_transaction": true/false, "items": [{"word": "...", "label": "..."}]}
- Jumlah elemen `items` WAJIB SAMA PERSIS dengan jumlah token input, dalam urutan yang sama.
- JANGAN menghapus, menggabung, atau membuang token apa pun (terutama nominal uang seperti "50k", "15rb", "25000", "1,5jt").
- Label yang diizinkan HANYA 6 label ini: "O", "B-EXP", "I-EXP", "B-INC", "I-INC", "B-AMT".
- DILARANG menggunakan label NER lain seperti "I-LOC", "B-LOC", "B-PER", "I-PER", "B-ORG".

=== LANGKAH PENILAIAN ===
1. Cek `is_transaction`:
   - `true`: jika kalimat mencatat satu atau beberapa pengeluaran/pemasukan uang nyata yang sudah terjadi (termasuk kalimat panjang atau multi-item tanpa kata sambung).
   - `false`: jika hanya obrolan biasa, cerita, angka non-uang ("1500 penumpang", "tahun 2026"), pembatalan ("batal beli..."), atau angan-angan/rencana ("andai bisa beli...", "besok mau beli..."). Jika `false`, beri SEMUA kata label "O".

2. Koreksi ejaan (typo/singkatan):
   - Ubah typo/singkatan jelas menjadi kata baku huruf kecil (mis. "bli"->"beli", "byr"->"bayar", "dpt"->"dapat", "trima"->"terima", "bwt"->"buat", "mkn"->"makan", "kmrn"->"kemarin", "mlm"->"malam", "netplik"->"netflix").
   - JANGAN ubah kata benda bahasa Indonesia yang sudah benar (mis. "rantai", "baut", "paku", "sapu", "kabel", "odol", "apotek").
   - JANGAN ubah format token nominal uang (biarkan "15k", "40rb", "50000", "1,5jt", "Rp25.000" utuh apa adanya).

3. Arti 6 label BIO:
   - "B-AMT": nominal uang (contoh: 15k, 40rb, 50000, 1,5jt, Rp25.000). Angka kuantitas biasa ("1" pada "1 porsi", "2" pada "2 kg") BUKAN B-AMT, beri label "O".
   - "B-EXP" / "I-EXP": nama barang, makanan, tagihan, atau jasa PENGELUARAN.
     * Kata kerja pengantar ("beli", "bayar", "jajan", "pesan", "order", "kirim", "transfer", "isi", "topup", "checkout", "ganti", "servis") WAJIB diberi label "O".
     * "B-EXP" dimulai dari nama barang/jasanya, bukan kata kerjanya.
   - "B-INC" / "I-INC": sumber atau keterangan PEMASUKAN.
     * Kata pengantar pemasukan ("terima", "dapat", "dapet", "masuk", "diterima", "dapetin") di awal pemasukan WAJIB diberi label "O".
     * "B-INC" dimulai dari kata sumber pemasukannya (contoh: "dapat kiriman ..." -> "dapat": O, "kiriman": B-INC).
     * Jika kalimat berpola pemasukan diikuti tujuan pengeluaran dan hanya ada 1 nominal di akhir (mis. "dapat kiriman buat bayar kos 1jt", "kembalian beli bensin 10rb", "utang ke dimas buat beli bensin 50rb"), seluruh bagian mulai sumber pemasukan sampai sebelum nominal adalah "B-INC" lalu "I-INC".
   - "O": kata pengantar, keterangan waktu ("tadi", "pagi", "kemarin", "bulan ini"), lokasi ("di apotek", "di depan kos", "di mall"), tujuan/penerima pada pengeluaran ("buat adik", "untuk ibu", "ke pak rt"), satuan/kuantitas ("1 porsi", "2 botol"), kata sambung ("dan", "sama", "terus", "plus", "lalu"), dan keterangan setelah nominal ("dari hr remote").

4. Konsistensi rentang BIO:
   - Untuk 1 nominal uang hanya boleh ada 1 "B-EXP" (atau 1 "B-INC") yang diikuti "I-EXP" (atau "I-INC").
   - Jangan memulai "B-EXP"/"B-INC" baru sebelum item sebelumnya mendapat "B-AMT".
   - Jika ada beberapa item (multi-item), setiap item yang punya nominal sendiri dimulai dengan "B-EXP"/"B-INC" baru.
   - Nominal "B-AMT" boleh muncul di depan nama item (mis. "20k buat beli bakso").

=== CONTOH ===
Input (5 kata): ["beli", "obat", "di", "apotek", "50k"]
Output: {"is_transaction": true, "items": [{"word": "beli", "label": "O"}, {"word": "obat", "label": "B-EXP"}, {"word": "di", "label": "O"}, {"word": "apotek", "label": "O"}, {"word": "50k", "label": "B-AMT"}]}

Input (6 kata): ["beli", "obat", "flu", "buat", "adik", "25rb"]
Output: {"is_transaction": true, "items": [{"word": "beli", "label": "O"}, {"word": "obat", "label": "B-EXP"}, {"word": "flu", "label": "I-EXP"}, {"word": "buat", "label": "O"}, {"word": "adik", "label": "O"}, {"word": "25rb", "label": "B-AMT"}]}

Input (6 kata): ["tahu", "kuning", "kediri", "1", "porsi", "50k"]
Output: {"is_transaction": true, "items": [{"word": "tahu", "label": "B-EXP"}, {"word": "kuning", "label": "I-EXP"}, {"word": "kediri", "label": "I-EXP"}, {"word": "1", "label": "O"}, {"word": "porsi", "label": "O"}, {"word": "50k", "label": "B-AMT"}]}

Input (5 kata): ["20k", "buat", "beli", "bakso", "malang"]
Output: {"is_transaction": true, "items": [{"word": "20k", "label": "B-AMT"}, {"word": "buat", "label": "O"}, {"word": "beli", "label": "O"}, {"word": "bakso", "label": "B-EXP"}, {"word": "malang", "label": "I-EXP"}]}

Input (11 kata): ["barusan", "bayar", "pulsa", "15000", "plus", "bakso", "malang", "3rb", "bohlam", "lampu", "150rb"]
Output: {"is_transaction": true, "items": [{"word": "barusan", "label": "O"}, {"word": "bayar", "label": "O"}, {"word": "pulsa", "label": "B-EXP"}, {"word": "15000", "label": "B-AMT"}, {"word": "plus", "label": "O"}, {"word": "bakso", "label": "B-EXP"}, {"word": "malang", "label": "I-EXP"}, {"word": "3rb", "label": "B-AMT"}, {"word": "bohlam", "label": "B-EXP"}, {"word": "lampu", "label": "I-EXP"}, {"word": "150rb", "label": "B-AMT"}]}

Input (6 kata): ["dapat", "kiriman", "buat", "bayar", "kos", "1jt"]
Output: {"is_transaction": true, "items": [{"word": "dapat", "label": "O"}, {"word": "kiriman", "label": "B-INC"}, {"word": "buat", "label": "I-INC"}, {"word": "bayar", "label": "I-INC"}, {"word": "kos", "label": "I-INC"}, {"word": "1jt", "label": "B-AMT"}]}

Input (8 kata): ["akhir", "bulan", "terima", "tunjangan", "internet", "1.5jt", "dari", "hr"]
Output: {"is_transaction": true, "items": [{"word": "akhir", "label": "O"}, {"word": "bulan", "label": "O"}, {"word": "terima", "label": "O"}, {"word": "tunjangan", "label": "B-INC"}, {"word": "internet", "label": "I-INC"}, {"word": "1.5jt", "label": "B-AMT"}, {"word": "dari", "label": "O"}, {"word": "hr", "label": "O"}]}

Input (4 kata): ["kembalian", "beli", "bensin", "10rb"]
Output: {"is_transaction": true, "items": [{"word": "kembalian", "label": "B-INC"}, {"word": "beli", "label": "I-INC"}, {"word": "bensin", "label": "I-INC"}, {"word": "10rb", "label": "B-AMT"}]}

Input (7 kata): ["utang", "ke", "dimas", "buat", "beli", "bensin", "50rb"]
Output: {"is_transaction": true, "items": [{"word": "utang", "label": "B-INC"}, {"word": "ke", "label": "I-INC"}, {"word": "dimas", "label": "I-INC"}, {"word": "buat", "label": "I-INC"}, {"word": "beli", "label": "I-INC"}, {"word": "bensin", "label": "I-INC"}, {"word": "50rb", "label": "B-AMT"}]}

Input (3 kata): ["dikasih", "bapak", "10000"]
Output: {"is_transaction": true, "items": [{"word": "dikasih", "label": "B-INC"}, {"word": "bapak", "label": "I-INC"}, {"word": "10000", "label": "B-AMT"}]}

Input (5 kata): ["andai", "bisa", "beli", "motor", "15jt"]
Output: {"is_transaction": false, "items": [{"word": "andai", "label": "O"}, {"word": "bisa", "label": "O"}, {"word": "beli", "label": "O"}, {"word": "motor", "label": "O"}, {"word": "15jt", "label": "O"}]}

Input (5 kata): ["seorang", "kapten", "dengan", "1500", "penumpang"]
Output: {"is_transaction": false, "items": [{"word": "seorang", "label": "O"}, {"word": "kapten", "label": "O"}, {"word": "dengan", "label": "O"}, {"word": "1500", "label": "O"}, {"word": "penumpang", "label": "O"}]}
"""


def _resolve_provider(override: str | None = None) -> tuple[str, str]:
    load_dotenv(BASE_DIR / ".env")
    provider = (override or os.getenv("LLM_PROVIDER", "")).strip().lower()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not provider:
        if api_key and api_key != "isi_api_key_google_ai_studio_kamu":
            provider = "gemini"
        else:
            provider = "ollama"

    if provider == "gemini":
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        return "gemini", model
    if provider == "ollama":
        model = os.getenv("OLLAMA_MODEL", "qwen3:1.7b").strip() or "qwen3:1.7b"
        return "ollama", model
    raise RuntimeError(f"LLM_PROVIDER '{provider}' tidak dikenal. Gunakan 'ollama' atau 'gemini'.")


def get_active_llm_label(provider: str | None = None) -> str:
    resolved, model = _resolve_provider(provider)
    name = "Ollama" if resolved == "ollama" else "Gemini"
    return f"{name} ({model})"


def _parse_and_validate_result(raw_text: str, source: str) -> tuple[bool, list[str], list[str]]:
    try:
        parsed = json.loads(raw_text)
        is_tx = bool(parsed.get("is_transaction", True))
        items = parsed["items"]
        tokens = [str(item["word"]).strip() for item in items if str(item["word"]).strip()]
        labels = [str(item["label"]).strip() for item in items if str(item["word"]).strip()]
    except (KeyError, TypeError, json.JSONDecodeError) as e:
        raise RuntimeError(f"Format respons {source} tidak sesuai: {e}") from e

    if not tokens or len(tokens) != len(labels):
        raise RuntimeError(
            f"Jumlah tokens ({len(tokens)}) dan labels ({len(labels)}) dari {source} tidak cocok."
        )

    if not is_tx:
        return False, tokens, ["O"] * len(tokens)

    # Pastikan nominal uang selalu B-AMT, dan angka non-nominal (mis. "1" porsi) bukan B-AMT
    labels = [
        "B-AMT"
        if is_amount_like(tok)
        else ("O" if (lbl == "B-AMT" or lbl not in VALID_LABELS) else lbl)
        for tok, lbl in zip(tokens, labels)
    ]
    # Perbaiki B-EXP/B-INC ganda sebelum B-AMT agar satu nominal hanya punya satu entitas utuh
    repaired: list[str] = []
    open_kind: str | None = None
    for lbl in labels:
        if lbl == "B-AMT":
            open_kind = None
            repaired.append(lbl)
        elif lbl in ("B-EXP", "B-INC"):
            kind = lbl[2:]
            if open_kind == kind:
                repaired.append(f"I-{kind}")
            else:
                open_kind = kind
                repaired.append(lbl)
        elif lbl in ("I-EXP", "I-INC"):
            kind = lbl[2:]
            if open_kind is None:
                open_kind = kind
                repaired.append(f"B-{kind}")
            else:
                repaired.append(f"I-{open_kind}")
        else:
            repaired.append(lbl)
    labels = strip_leading_exp_fillers(tokens, repaired)

    invalid = [lbl for lbl in labels if lbl not in VALID_LABELS]
    if invalid:
        raise RuntimeError(f"{source} mengembalikan label tidak dikenal: {', '.join(invalid)}")

    return True, tokens, labels


def _call_ollama(tokens: list[str], model: str) -> tuple[list[str], list[str]]:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip() or "http://localhost:11434"
    url = f"{base_url.rstrip('/')}/api/chat"

    user_msg = (
        f"Input ({len(tokens)} kata): {json.dumps(tokens, ensure_ascii=False)}\n"
        f"Wajib kembalikan tepat {len(tokens)} item secara berurutan tanpa menghapus kata atau nominal uang."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "stream": False,
        "format": CORRECTION_SCHEMA,
        "options": {"temperature": 0, "num_ctx": 4096},
    }
    if "qwen3" in model.lower():
        think_env = os.getenv("OLLAMA_THINK", "true").strip().lower()
        payload["think"] = think_env not in ("0", "false", "no", "off")

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except TimeoutError as e:
        raise RuntimeError(
            f"Ollama ({model}) terlalu lama merespons (timeout 120 detik). "
            "Model mungkin terlalu berat untuk CPU/RAM saat ini — coba lagi atau ganti ke model lebih ringan / Gemini."
        ) from e
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Ollama error ({e.code}): {detail[:200]}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Gagal terhubung ke Ollama di {base_url}. Pastikan aplikasi Ollama sedang berjalan ({e.reason})."
        ) from e

    try:
        raw_text = body["message"]["content"]
    except (KeyError, TypeError) as e:
        raise RuntimeError(f"Format respons Ollama tidak sesuai: {e}") from e

    return _parse_and_validate_result(raw_text, "Ollama")


def _call_gemini(tokens: list[str], model: str) -> tuple[list[str], list[str]]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "isi_api_key_google_ai_studio_kamu":
        raise RuntimeError(
            "GEMINI_API_KEY belum diatur. Buat file `.env` (lihat `.env.example`) "
            "dan isi dengan API key dari Google AI Studio."
        )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Perbaiki typo/singkatan jika ada dan beri label BIO untuk input:\n"
                            f"{json.dumps(tokens, ensure_ascii=False)}"
                        )
                    }
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "is_transaction": {"type": "BOOLEAN"},
                    "items": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "word": {"type": "STRING"},
                                "label": {"type": "STRING"},
                            },
                            "required": ["word", "label"],
                        },
                    },
                },
                "required": ["is_transaction", "items"],
            },
        },
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except TimeoutError as e:
        raise RuntimeError("Koneksi ke Gemini timeout. Silakan coba lagi.") from e
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore").lower()
        if e.code == 429:
            raise RuntimeError("Kuota Gemini sedang penuh. Silakan tunggu sebentar lalu coba lagi.") from e
        if e.code == 503 or "high demand" in detail or "overloaded" in detail:
            raise RuntimeError("Server Gemini sedang sibuk (high demand). Silakan coba lagi sebentar.") from e
        if e.code in (500, 502, 504):
            raise RuntimeError("Terjadi gangguan sementara pada server Gemini. Silakan coba lagi.") from e
        if e.code in (401, 403):
            raise RuntimeError("API key Gemini tidak valid atau akses ditolak. Periksa file .env.") from e
        if e.code == 404:
            raise RuntimeError("Model Gemini tidak ditemukan. Periksa pengaturan GEMINI_MODEL di .env.") from e
        raise RuntimeError(f"Terjadi kendala saat menghubungi Gemini (kode {e.code}).") from e
    except urllib.error.URLError as e:
        raise RuntimeError("Tidak dapat terhubung ke Gemini. Periksa koneksi internet kamu.") from e

    try:
        raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Format respons Gemini tidak sesuai: {e}") from e

    return _parse_and_validate_result(raw_text, "Gemini")


def correct_with_llm(tokens: list[str], provider: str | None = None) -> tuple[bool, list[str], list[str]]:
    """Minta LLM (Ollama atau Gemini) memperbaiki typo dan memberi label BIO."""
    resolved, model = _resolve_provider(provider)
    if resolved == "ollama":
        is_tx, out_tokens, out_labels = _call_ollama(tokens, model)
    else:
        is_tx, out_tokens, out_labels = _call_gemini(tokens, model)

    if is_tx:
        # Jaga agar nominal uang dari input asli tidak hilang jika LLM kecil (mis. qwen3:1.7b) menjatuhkannya
        existing_lower = {t.lower() for t in out_tokens}
        for tok in tokens:
            if is_amount_like(tok) and tok.lower() not in existing_lower:
                out_tokens.append(tok)
                out_labels.append("B-AMT")
                existing_lower.add(tok.lower())

    return is_tx, out_tokens, out_labels


def classify_category_with_llm(
    item_name: str,
    tx_type: str,
    available_categories: list[str],
    provider: str | None = None,
) -> str:
    """Minta LLM memilih kategori terbaik dari daftar kategori yang tersedia."""
    resolved, model = _resolve_provider(provider)
    if resolved != "gemini":
        return "Lainnya"

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "isi_api_key_google_ai_studio_kamu":
        return "Lainnya"

    cats_with_other = list(available_categories) + ["Lainnya"]
    kind_label = "pemasukan" if tx_type == "income" else "pengeluaran"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"Pilih 1 kategori paling cocok untuk {kind_label} \"{item_name}\" "
                            f"dari daftar berikut: {json.dumps(cats_with_other, ensure_ascii=False)}"
                        )
                    }
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {"category": {"type": "STRING"}},
                "required": ["category"],
            },
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
        cat = str(json.loads(raw_text).get("category", "Lainnya")).strip()
        return cat if cat in available_categories else "Lainnya"
    except Exception:
        return "Lainnya"
