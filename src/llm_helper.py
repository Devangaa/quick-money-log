import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

from features import is_amount_like

BASE_DIR = Path(__file__).resolve().parent.parent
VALID_LABELS = {"O", "B-EXP", "I-EXP", "B-INC", "I-INC", "B-AMT"}

CORRECTION_SCHEMA = {
    "type": "object",
    "properties": {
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
        }
    },
    "required": ["items"],
}

SYSTEM_PROMPT = """Kamu adalah asisten koreksi ejaan dan pelabel BIO untuk catatan keuangan bahasa Indonesia.
Kembalikan JSON {"items": [{"word": "...", "label": "..."}]} untuk setiap kata secara berurutan.

Aturan:
1. Perbaiki typo/singkatan jelas menjadi kata baku huruf kecil (mis. "bli" -> "beli", "netplik" -> "netflix"), KECUALI nominal uang (biarkan "15k", "40rb", "10000" tetap utuh).
2. Label BIO:
   - B-EXP: kata pertama nama pengeluaran (barang/makanan/jasa).
   - I-EXP: kata lanjutan dari nama pengeluaran yang sama.
   - B-INC: kata pertama sumber pemasukan.
   - I-INC: kata lanjutan dari sumber pemasukan yang sama.
   - B-AMT: nominal uang (15k, 40rb, 10000, 1,5jt).
   - O: kata pengantar/waktu/lokasi/sambung (beli, bayar, di, warung, tadi, malam, dan, sama).
3. Jangan memulai B-EXP/B-INC baru sebelum item sebelumnya mendapat B-AMT. Jika hanya ada 1 nominal di akhir, gabungkan dengan I-EXP/I-INC.

Contoh:
Input: ["soto", "ayam", "15k"]
Output: {"items": [{"word": "soto", "label": "B-EXP"}, {"word": "ayam", "label": "I-EXP"}, {"word": "15k", "label": "B-AMT"}]}

Input: ["bli", "bubur", "ayam", "40k"]
Output: {"items": [{"word": "beli", "label": "O"}, {"word": "bubur", "label": "B-EXP"}, {"word": "ayam", "label": "I-EXP"}, {"word": "40k", "label": "B-AMT"}]}

Input: ["beli", "nasi", "goreng", "mawut", "sama", "telur", "15k"]
Output: {"items": [{"word": "beli", "label": "O"}, {"word": "nasi", "label": "B-EXP"}, {"word": "goreng", "label": "I-EXP"}, {"word": "mawut", "label": "I-EXP"}, {"word": "sama", "label": "O"}, {"word": "telur", "label": "I-EXP"}, {"word": "15k", "label": "B-AMT"}]}

Input: ["dikasih", "bapak", "10000"]
Output: {"items": [{"word": "dikasih", "label": "B-INC"}, {"word": "bapak", "label": "I-INC"}, {"word": "10000", "label": "B-AMT"}]}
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
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b").strip() or "qwen2.5:1.5b"
        return "ollama", model
    raise RuntimeError(f"LLM_PROVIDER '{provider}' tidak dikenal. Gunakan 'ollama' atau 'gemini'.")


def get_active_llm_label(provider: str | None = None) -> str:
    resolved, model = _resolve_provider(provider)
    name = "Ollama" if resolved == "ollama" else "Gemini"
    return f"{name} ({model})"


def _parse_and_validate_result(raw_text: str, source: str) -> tuple[list[str], list[str]]:
    try:
        parsed = json.loads(raw_text)
        items = parsed["items"]
        tokens = [str(item["word"]).strip() for item in items if str(item["word"]).strip()]
        labels = [str(item["label"]).strip() for item in items if str(item["word"]).strip()]
    except (KeyError, TypeError, json.JSONDecodeError) as e:
        raise RuntimeError(f"Format respons {source} tidak sesuai: {e}") from e

    if not tokens or len(tokens) != len(labels):
        raise RuntimeError(
            f"Jumlah tokens ({len(tokens)}) dan labels ({len(labels)}) dari {source} tidak cocok."
        )

    # Pastikan token nominal uang selalu mendapat label B-AMT
    labels = [
        "B-AMT" if is_amount_like(tok) else lbl
        for tok, lbl in zip(tokens, labels)
    ]

    invalid = [lbl for lbl in labels if lbl not in VALID_LABELS]
    if invalid:
        raise RuntimeError(f"{source} mengembalikan label tidak dikenal: {', '.join(invalid)}")

    return tokens, labels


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
        "options": {"temperature": 0},
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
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
                    }
                },
                "required": ["items"],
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
