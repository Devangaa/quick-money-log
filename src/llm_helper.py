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
                    "label": {"type": "string"},
                },
                "required": ["word", "label"],
            },
        },
    },
    "required": ["is_transaction", "items"],
}

SYSTEM_PROMPT = """Kamu adalah asisten koreksi ejaan, verifikasi transaksi, dan pelabel BIO untuk catatan keuangan bahasa Indonesia.
Kembalikan JSON {"is_transaction": true/false, "items": [{"word": "...", "label": "..."}]} untuk setiap kata secara berurutan.

Aturan:
1. Tentukan `is_transaction`:
   - `true`: jika kalimat mencatat satu atau beberapa pengeluaran/pemasukan uang yang nyata/sudah terjadi (meskipun panjang atau ada beberapa item berderet tanpa kata sambung seperti "pulsa 15000 bakso 3rb lampu 150rb").
   - `false`: jika kalimat hanya obrolan biasa, cerita, angka non-uang ("1500 penumpang", "tahun 2026"), pembatalan ("batal beli..."), atau angan-angan/rencana ("andai bisa beli...", "besok mau beli..."). Jika `false`, beri semua kata label "O".
2. Perbaiki typo/singkatan jelas menjadi kata baku huruf kecil (mis. "bli" -> "beli", "netplik" -> "netflix"), KECUALI nominal uang (biarkan "15k", "40rb", "10000" tetap utuh).
3. Label BIO:
   - B-EXP / I-EXP: nama pengeluaran (barang/makanan/jasa). Kata kerja pengantar seperti "beli", "bayar", "jajan", "pesan", "kirim", "transfer", "isi", "topup" wajib diberi label "O", B-EXP dimulai dari nama barang/jasanya.
   - B-INC / I-INC: sumber pemasukan.
   - B-AMT: nominal uang (15k, 40rb, 10000, 1,5jt).
   - O: kata pengantar/waktu/lokasi/sambung/kuantitas ("1 porsi", "2 gelas").
4. Jangan memulai B-EXP/B-INC baru sebelum item sebelumnya mendapat B-AMT.
5. Nominal (B-AMT) boleh muncul di depan nama item (mis. "20k buat beli bakso").
6. Jika kalimat diawali kata pemasukan seperti "dapat kiriman buat ...", "kembalian beli ...", atau "dikasih ... untuk ...", dan hanya ada 1 nominal di akhir, seluruh kalimat itu adalah PEMASUKAN (`B-INC`/`I-INC`), bukan pengeluaran!

Contoh:
Input: ["dapat", "kiriman", "buat", "bayar", "kos", "1jt"]
Output: {"is_transaction": true, "items": [{"word": "dapat", "label": "B-INC"}, {"word": "kiriman", "label": "I-INC"}, {"word": "buat", "label": "I-INC"}, {"word": "bayar", "label": "I-INC"}, {"word": "kos", "label": "I-INC"}, {"word": "1jt", "label": "B-AMT"}]}

Input: ["kembalian", "beli", "bensin", "10rb"]
Output: {"is_transaction": true, "items": [{"word": "kembalian", "label": "B-INC"}, {"word": "beli", "label": "I-INC"}, {"word": "bensin", "label": "I-INC"}, {"word": "10rb", "label": "B-AMT"}]}
Input: ["andai", "bisa", "beli", "motor", "15jt"]
Output: {"is_transaction": false, "items": [{"word": "andai", "label": "O"}, {"word": "bisa", "label": "O"}, {"word": "beli", "label": "O"}, {"word": "motor", "label": "O"}, {"word": "15jt", "label": "O"}]}

Input: ["seorang", "kapten", "dengan", "1500", "penumpang"]
Output: {"is_transaction": false, "items": [{"word": "seorang", "label": "O"}, {"word": "kapten", "label": "O"}, {"word": "dengan", "label": "O"}, {"word": "1500", "label": "O"}, {"word": "penumpang", "label": "O"}]}

Input: ["barusan", "bayar", "pulsa", "15000", "plus", "bakso", "malang", "3rb", "bohlam", "lampu", "150rb"]
Output: {"is_transaction": true, "items": [{"word": "barusan", "label": "O"}, {"word": "bayar", "label": "O"}, {"word": "pulsa", "label": "B-EXP"}, {"word": "15000", "label": "B-AMT"}, {"word": "plus", "label": "O"}, {"word": "bakso", "label": "B-EXP"}, {"word": "malang", "label": "I-EXP"}, {"word": "3rb", "label": "B-AMT"}, {"word": "bohlam", "label": "B-EXP"}, {"word": "lampu", "label": "I-EXP"}, {"word": "150rb", "label": "B-AMT"}]}

Input: ["beli", "obat", "flu", "buat", "adik", "25rb"]
Output: {"is_transaction": true, "items": [{"word": "beli", "label": "O"}, {"word": "obat", "label": "B-EXP"}, {"word": "flu", "label": "I-EXP"}, {"word": "buat", "label": "I-EXP"}, {"word": "adik", "label": "I-EXP"}, {"word": "25rb", "label": "B-AMT"}]}

Input: ["soto", "ayam", "15k"]
Output: {"is_transaction": true, "items": [{"word": "soto", "label": "B-EXP"}, {"word": "ayam", "label": "I-EXP"}, {"word": "15k", "label": "B-AMT"}]}

Input: ["tahu", "kuning", "kediri", "1", "porsi", "50k"]
Output: {"is_transaction": true, "items": [{"word": "tahu", "label": "B-EXP"}, {"word": "kuning", "label": "I-EXP"}, {"word": "kediri", "label": "I-EXP"}, {"word": "1", "label": "O"}, {"word": "porsi", "label": "O"}, {"word": "50k", "label": "B-AMT"}]}

Input: ["dikasih", "bapak", "10000"]
Output: {"is_transaction": true, "items": [{"word": "dikasih", "label": "B-INC"}, {"word": "bapak", "label": "I-INC"}, {"word": "10000", "label": "B-AMT"}]}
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
        "B-AMT" if is_amount_like(tok) else ("O" if lbl == "B-AMT" else lbl)
        for tok, lbl in zip(tokens, labels)
    ]
    labels = strip_leading_exp_fillers(tokens, labels)

    invalid = [lbl for lbl in labels if lbl not in VALID_LABELS]
    if invalid:
        raise RuntimeError(f"{source} mengembalikan label tidak dikenal: {', '.join(invalid)}")

    return True, tokens, labels


def _call_ollama(tokens: list[str], model: str) -> tuple[list[str], list[str]]:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip() or "http://localhost:11434"
    url = f"{base_url.rstrip('/')}/api/chat"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Input: " + json.dumps(tokens, ensure_ascii=False)
                ),
            },
        ],
        "stream": False,
        "format": CORRECTION_SCHEMA,
        "options": {"temperature": 0, "num_ctx": 1024},
    }
    if "qwen3" in model.lower():
        payload["think"] = False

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


def correct_with_llm(tokens: list[str], provider: str | None = None) -> tuple[list[str], list[str]]:
    """Minta LLM (Ollama atau Gemini) memperbaiki typo dan memberi label BIO."""
    resolved, model = _resolve_provider(provider)
    if resolved == "ollama":
        return _call_ollama(tokens, model)
    return _call_gemini(tokens, model)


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
