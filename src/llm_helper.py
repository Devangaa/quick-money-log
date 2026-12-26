import json
import os
import re
import time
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


def _parse_model_list(list_env: str, single_env: str) -> list[str]:
    raw_list = os.getenv(list_env, "").strip()
    if raw_list:
        models = [m.strip() for m in raw_list.split(",") if m.strip()]
        if models:
            return models
    single = os.getenv(single_env, "").strip()
    return [single] if single else []


def get_available_llm_choices() -> list[tuple[str, str]]:
    """Ambil daftar (provider:model, label) dari .env tanpa hardcode nama model."""
    load_dotenv(BASE_DIR / ".env", override=True)
    choices: list[tuple[str, str]] = []
    specs = (
        ("gemini", "Gemini", "GEMINI_MODELS", "GEMINI_MODEL"),
        ("openrouter", "OpenRouter", "OPENROUTER_MODELS", "OPENROUTER_MODEL"),
        ("ollama", "Ollama", "OLLAMA_MODELS", "OLLAMA_MODEL"),
    )
    for prov, display, list_env, single_env in specs:
        for model in _parse_model_list(list_env, single_env):
            choices.append((f"{prov}:{model}", f"{display} ({model})"))
    return choices


def _default_model_for(prov: str) -> str:
    env_map = {
        "gemini": ("GEMINI_MODEL", "GEMINI_MODELS"),
        "openrouter": ("OPENROUTER_MODEL", "OPENROUTER_MODELS"),
        "ollama": ("OLLAMA_MODEL", "OLLAMA_MODELS"),
    }
    single_env, list_env = env_map[prov]
    single = os.getenv(single_env, "").strip()
    if single:
        return single
    models = _parse_model_list(list_env, single_env)
    if models:
        return models[0]
    raise RuntimeError(f"Model default untuk '{prov}' belum diatur di file .env ({single_env} / {list_env}).")


def _resolve_provider(override: str | None = None) -> tuple[str, str]:
    load_dotenv(BASE_DIR / ".env", override=True)
    provider = (override or os.getenv("LLM_PROVIDER", "")).strip()
    provider_l = provider.lower()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not provider_l:
        if api_key and api_key != "isi_api_key_google_ai_studio_kamu":
            provider_l = "gemini"
        else:
            provider_l = "ollama"

    for prov in ("gemini", "openrouter", "ollama"):
        if provider_l.startswith(f"{prov}:"):
            model = provider.split(":", 1)[1].strip() or _default_model_for(prov)
            return prov, model
        if provider_l == prov:
            return prov, _default_model_for(prov)

    raise RuntimeError(f"LLM_PROVIDER '{provider}' tidak dikenal. Gunakan 'ollama', 'gemini', atau 'openrouter'.")


def get_active_llm_label(provider: str | None = None) -> str:
    resolved, model = _resolve_provider(provider)
    names = {"ollama": "Ollama", "gemini": "Gemini", "openrouter": "OpenRouter"}
    return f"{names.get(resolved, resolved)} ({model})"


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _repair_labels(tokens: list[str], labels: list) -> list[str]:
    """Rapikan label dari LLM: nominal selalu B-AMT, dan urutan BIO harus valid."""
    labels = [str(lbl).strip() for lbl in labels]
    # Pastikan nominal uang selalu B-AMT, dan angka non-nominal (mis. "1" porsi) bukan B-AMT
    labels = [
        "B-AMT"
        if is_amount_like(tok)
        else ("O" if (lbl == "B-AMT" or lbl not in VALID_LABELS) else lbl)
        for tok, lbl in zip(tokens, labels)
    ]
    # Satu nominal hanya punya satu entitas utuh, dan tidak boleh ada I- tanpa B-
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
            if open_kind is None:
                open_kind = lbl[2:]
                repaired.append(f"B-{open_kind}")
            else:
                repaired.append(f"I-{open_kind}")
        else:
            repaired.append(lbl)
    return strip_leading_exp_fillers(tokens, repaired)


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

    labels = _repair_labels(tokens, labels)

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

    gemini_timeout = 120 if "3.8" in model.lower() else 20
    try:
        with urllib.request.urlopen(req, timeout=gemini_timeout) as resp:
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


def _call_openrouter(tokens: list[str], model: str) -> tuple[bool, list[str], list[str]]:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key or api_key == "isi_api_key_openrouter_kamu":
        raise RuntimeError("OPENROUTER_API_KEY belum diisi di file .env.")

    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip() or "https://openrouter.ai/api/v1"
    url = f"{base_url.rstrip('/')}/chat/completions"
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
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except TimeoutError as e:
        raise RuntimeError(f"Koneksi ke OpenRouter ({model}) timeout. Silakan coba lagi.") from e
    except urllib.error.HTTPError as e:
        if e.code == 429:
            raise RuntimeError("Kuota/rate limit OpenRouter sedang penuh (429). Silakan tunggu sebentar.") from e
        if e.code in (401, 403):
            raise RuntimeError("API key OpenRouter tidak valid atau akses ditolak. Periksa file .env.") from e
        if e.code == 404:
            raise RuntimeError(f"Model OpenRouter '{model}' tidak ditemukan. Periksa OPENROUTER_MODEL di .env.") from e
        raise RuntimeError(f"Terjadi kendala saat menghubungi OpenRouter (kode {e.code}).") from e
    except urllib.error.URLError as e:
        raise RuntimeError("Tidak dapat terhubung ke OpenRouter. Periksa koneksi internet kamu.") from e

    try:
        raw_text = _extract_json_text(body["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Format respons OpenRouter tidak sesuai: {e}") from e

    return _parse_and_validate_result(raw_text, "OpenRouter")


# Label CRF dengan keyakinan >= nilai ini tidak boleh diubah AI. Isi 1.01 untuk mematikan kunci.
LOCK_CONFIDENCE = 0.98

_RULES_TEXT = SYSTEM_PROMPT.split("=== LANGKAH PENILAIAN ===")[1].split("=== CONTOH ===")[0].strip()

BATCH_PROMPT = (
    "Kamu adalah PEMERIKSA hasil model CRF untuk aplikasi pencatatan keuangan bahasa Indonesia. "
    "Kalimat yang dikirim adalah kalimat yang diragukan model.\n\n"
    "=== DATA PER KALIMAT ===\n"
    "- tokens: kata-kata kalimat.\n"
    "- draft: label tebakan CRF, satu per token.\n"
    "- ragu: token (beserta posisinya, mulai dari 0) yang keyakinan CRF-nya rendah.\n\n"
    "=== CARA MEMERIKSA ===\n"
    "- Baca seluruh kalimat, lalu fokus pada token di `ragu`.\n"
    "- Pertahankan label draft kecuali jelas melanggar aturan di bawah.\n"
    "- Jangan mengubah B-/I- menjadi O hanya karena tidak yakin. Nama item sering panjang "
    "(merek, jenis, ukuran, asal daerah) dan semua katanya termasuk item.\n"
    "- Draft bisa salah, jadi perbaiki jika memang melanggar aturan, termasuk item yang terlewat (O padahal nama item).\n"
    "- Jangan mengoreksi ejaan; abaikan aturan koreksi typo, salin token apa adanya.\n\n"
    "=== ATURAN PELABELAN ===\n" + _RULES_TEXT + "\n"
    "- Beberapa item dengan SATU harga bersama: hanya item pertama yang B-, kata sambungnya O, "
    "item berikutnya I- (\"tiket kereta dan nasi kuning 300rb\" -> B-EXP I-EXP O I-EXP I-EXP B-AMT).\n\n"
    "=== FORMAT OUTPUT ===\n"
    "Balas HANYA JSON. `pairs` berisi \"token|label\" untuk SETIAP token, urut dan sama banyak dengan tokens.\n"
    '{"results": [{"id": 0, "is_transaction": true, "pairs": ["beli|O", "obat|B-EXP", "50k|B-AMT"]}]}\n\n'
    "=== CONTOH ===\n"
    'Input: [{"id": 0, "tokens": ["beli", "kabel", "data", "type", "c", "35rb"], '
    '"draft": ["O", "B-EXP", "I-EXP", "O", "O", "B-AMT"], "ragu": ["3:type", "4:c"]}, '
    '{"id": 1, "tokens": ["dapat", "kiriman", "buat", "bayar", "kos", "1jt"], '
    '"draft": ["O", "B-INC", "O", "O", "B-EXP", "B-AMT"], "ragu": ["2:buat", "4:kos"]}, '
    '{"id": 2, "tokens": ["besok", "mau", "beli", "sepatu", "300rb"], '
    '"draft": ["O", "O", "O", "B-EXP", "B-AMT"], "ragu": ["3:sepatu"]}]\n'
    'Output: {"results": ['
    '{"id": 0, "is_transaction": true, "pairs": ["beli|O", "kabel|B-EXP", "data|I-EXP", "type|I-EXP", "c|I-EXP", "35rb|B-AMT"]}, '
    '{"id": 1, "is_transaction": true, "pairs": ["dapat|O", "kiriman|B-INC", "buat|I-INC", "bayar|I-INC", "kos|I-INC", "1jt|B-AMT"]}, '
    '{"id": 2, "is_transaction": false, "pairs": ["besok|O", "mau|O", "beli|O", "sepatu|O", "300rb|O"]}]}\n\n'
)


def _merge_row(
    tokens: list[str],
    row: dict,
    draft: list[str] | None,
    conf: list[float] | None,
) -> list[str] | None:
    """Validasi jawaban AI lalu gabungkan dengan draft CRF. None = jawaban ditolak."""
    pairs = row.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != len(tokens):
        return None
    labels = []
    for tok, pair in zip(tokens, pairs):
        word, sep, lbl = str(pair).rpartition("|")
        lbl = lbl.strip()
        if not sep or word.strip().lower() != tok.lower() or lbl not in VALID_LABELS:
            return None  # posisi bergeser atau label asing
        labels.append(lbl)
    # Bukan transaksi: jangan lewat _repair_labels, karena angka akan dipaksa jadi B-AMT
    if row.get("is_transaction") is False:
        return ["O"] * len(tokens)
    if draft and conf:
        labels = [d if c >= LOCK_CONFIDENCE else a for a, d, c in zip(labels, draft, conf)]
    return _repair_labels(tokens, labels)


def batch_label_with_llm(
    token_lists: list[list[str]],
    provider: str = "gemini",
    max_retries: int = 3,
    drafts: list[list[str]] | None = None,
    confidences: list[list[float]] | None = None,
) -> list[list[str] | None]:
    """Beri label BIO secara batch lewat Gemini atau Ollama tanpa mengubah token atau melakukan training."""
    if not token_lists:
        return []

    resolved, model = _resolve_provider(provider)
    items_payload = []
    for idx, toks in enumerate(token_lists):
        item: dict = {"id": idx, "tokens": toks}
        if drafts:
            item["draft"] = drafts[idx]
        if confidences:
            item["ragu"] = [
                f"{i}:{tok}" for i, (tok, c) in enumerate(zip(toks, confidences[idx])) if c < 0.90
            ]
        items_payload.append(item)
    prompt = BATCH_PROMPT + "Data:\n" + json.dumps(items_payload, ensure_ascii=False)

    batch_schema = {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "is_transaction": {"type": "boolean"},
                        "pairs": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["id", "is_transaction", "pairs"],
                },
            }
        },
        "required": ["results"],
    }

    if resolved == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip() or "http://localhost:11434"
        url = f"{base_url.rstrip('/')}/api/chat"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": batch_schema,
            "options": {"temperature": 0, "num_ctx": 8192},
        }
        if "qwen3" in model.lower():
            think_env = os.getenv("OLLAMA_THINK", "false").strip().lower()
            payload["think"] = think_env not in ("0", "false", "no", "off")
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw_text = body["message"]["content"]
            rows = json.loads(raw_text).get("results", [])
        except (TimeoutError, urllib.error.HTTPError, urllib.error.URLError, KeyError, TypeError, json.JSONDecodeError) as e:
            raise RuntimeError(f"Ollama batch error ({model}): {e}") from e
    elif resolved == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key or api_key == "isi_api_key_openrouter_kamu":
            raise RuntimeError("OPENROUTER_API_KEY belum diisi di file .env.")
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip() or "https://openrouter.ai/api/v1"
        url = f"{base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "Kembalikan HANYA JSON valid sesuai format yang diminta.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        retry_delays = (2, 5, 10)
        rows = None
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                raw_text = _extract_json_text(body["choices"][0]["message"]["content"])
                rows = json.loads(raw_text).get("results", [])
                break
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    time.sleep(retry_delays[min(attempt, len(retry_delays) - 1)])
                    continue
                if e.code == 429:
                    raise RuntimeError("Rate limit OpenRouter sedang penuh (429). Coba lagi sebentar.") from e
                raise RuntimeError(f"OpenRouter batch error (kode {e.code}).") from e
            except (TimeoutError, urllib.error.URLError) as e:
                last_err = e
                if attempt < max_retries:
                    time.sleep(retry_delays[min(attempt, len(retry_delays) - 1)])
                    continue
                raise RuntimeError(f"Koneksi batch ke OpenRouter gagal setelah {max_retries + 1} percobaan: {e}") from e
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
                raise RuntimeError(f"Gagal memproses respons batch OpenRouter: {e}") from e
        if rows is None:
            raise RuntimeError(f"OpenRouter batch gagal: {last_err}")
    else:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "isi_api_key_google_ai_studio_kamu":
            raise RuntimeError("GEMINI_API_KEY belum diisi di file .env.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        gemini_schema = {
            "type": "OBJECT",
            "properties": {
                "results": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "id": {"type": "INTEGER"},
                            "is_transaction": {"type": "BOOLEAN"},
                            "pairs": {"type": "ARRAY", "items": {"type": "STRING"}},
                        },
                        "required": ["id", "is_transaction", "pairs"],
                    },
                }
            },
            "required": ["results"],
        }
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": gemini_schema,
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        retry_delays = (2, 5, 10)
        batch_timeout = 180 if "3.8" in model.lower() else 120
        rows = None
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=batch_timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
                rows = json.loads(raw_text).get("results", [])
                break
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    time.sleep(retry_delays[min(attempt, len(retry_delays) - 1)])
                    continue
                if e.code == 429:
                    raise RuntimeError("Kuota Gemini sedang penuh (429). Coba lagi sebentar.") from e
                raise RuntimeError(f"Gemini batch error (kode {e.code}).") from e
            except (TimeoutError, urllib.error.URLError) as e:
                last_err = e
                if attempt < max_retries:
                    time.sleep(retry_delays[min(attempt, len(retry_delays) - 1)])
                    continue
                raise RuntimeError(f"Koneksi batch ke Gemini gagal setelah {max_retries + 1} percobaan: {e}") from e
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
                raise RuntimeError(f"Gagal memproses respons batch Gemini: {e}") from e
        if rows is None:
            raise RuntimeError(f"Gemini batch gagal: {last_err}")

    out: list[list[str] | None] = [None] * len(token_lists)
    for row in rows:
        if not isinstance(row, dict):
            continue
        idx = row.get("id")
        if not isinstance(idx, int) or not (0 <= idx < len(token_lists)):
            continue
        out[idx] = _merge_row(
            token_lists[idx],
            row,
            drafts[idx] if drafts else None,
            confidences[idx] if confidences else None,
        )
    return out


def batch_label_with_gemini(token_lists: list[list[str]]) -> list[list[str] | None]:
    return batch_label_with_llm(token_lists, provider="gemini")


def correct_with_llm(tokens: list[str], provider: str | None = None) -> tuple[bool, list[str], list[str]]:
    """Minta LLM (Ollama, Gemini, atau OpenRouter) memperbaiki typo dan memberi label BIO."""
    resolved, model = _resolve_provider(provider)
    if resolved == "ollama":
        is_tx, out_tokens, out_labels = _call_ollama(tokens, model)
    elif resolved == "openrouter":
        is_tx, out_tokens, out_labels = _call_openrouter(tokens, model)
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


CATEGORIES_PATH = BASE_DIR / "data" / "categories.json"
CATEGORY_BATCH_SIZE = 40
CATEGORY_HINT_LIMIT = 25

# Arti tiap kategori menurut pemilik aplikasi. Ubah di sini kalau maksudmu berbeda.
CATEGORY_GUIDE = {
    "expense": {
        "Makanan & Minuman": "makanan/minuman siap santap",
        "Belanja Rumah & Pribadi": "bahan dapur, sabun, perabot, pakaian, kebutuhan pribadi",
        "Transportasi & Perjalanan": "bensin, parkir, ojek, ongkir, servis kendaraan, tiket antarkota, penginapan",
        "Tagihan & Sewa": "listrik, air, internet, pulsa, kos, sewa tempat, iuran",
        "Kesehatan & Perawatan Diri": "obat, dokter, salon, perawatan tubuh",
        "Hiburan, Hobi & Olahraga": "tontonan, game, olahraga, hobi, perlengkapan acara",
        "Pendidikan, Kantor & Elektronik": "sekolah, kursus, alat tulis, cetak, komputer, gawai",
        "Digital & Iklan": "software, hosting, domain, lisensi, iklan online",
        "Bahan & Stok Usaha": "habis dipakai atau dijual lagi untuk usaha/ternak/kebun",
        "Alat & Perkakas": "dipakai berulang: perkakas, mesin, suku cadang, alat ukur",
        "Gaji & Upah": "upah atau honor yang KITA bayarkan",
        "Keuangan, Pajak & Izin": "pajak, cicilan, utang, asuransi, admin, izin",
        "Sosial & Hadiah": "sumbangan, kado, amplop, santunan"
    },
    "income": {
        "Gaji & Bonus": "dari pemberi kerja: gaji, lembur, tunjangan, bonus, tip",
        "Penjualan": "uang dari menjual barang, omzet, mesin jualan, aplikasi",
        "Jasa & Freelance": "bayaran atas pekerjaan atau keahlian, proyek, komisi",
        "Sewa, Tiket & Iuran": "sewa, tiket, iuran, pendaftaran, langganan dari pelanggan",
        "Pemberian, Hadiah & Donasi": "pemberian keluarga/orang lain, hadiah, donasi",
        "Pinjaman & Uang Kembali": "pinjaman diterima, pelunasan piutang, retur, reimburse, cashback",
        "Investasi": "dividen, saham, reksadana, valas"
    }
}

CATEGORY_RULES = """Aturan memutuskan (urut dari yang paling penting):
1. Hormati tipe transaksi. Kalimat "upah tukang" bertipe expense berarti KITA yang membayar.
2. Nilai inti transaksinya, bukan tujuan sesudahnya. "penjualan ukulele untuk beli kabel" = penjualan.
3. "retur beli X", "sisa beli X", "kembalian X" = uang kembali, apa pun barang X-nya.
4. "dp" atau "pelunasan" untuk pesanan barang/jasa mengikuti kategori barang/jasanya.
5. "kasbon", "pinjaman", "talangan" yang diterima = utang/talangan, apa pun tujuannya.
6. Perhatikan konteks pemakaian: barang untuk produksi atau dijual lagi = usaha; untuk rumah = kebutuhan rumah.
7. Pilih kategori paling spesifik. Kategori umum hanya kalau tidak ada yang lebih tepat.
8. "Lainnya" hanya jika benar-benar tidak ada kategori yang masuk akal."""

_PURPOSE_RE = re.compile(r"\s+(?:untuk|utk|buat|bwt|bt)\s+")
_HEAD_PREFIXES = ("retur", "sisa beli", "sisa bli", "kembalian", "kasbon", "penjualan")


def load_categories() -> dict:
    try:
        with open(CATEGORIES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def match_category_by_keyword_detail(
    item_name: str, tx_type: str, categories: dict
) -> tuple[str | None, bool, str | None]:
    """Cocokkan keyword dengan frasa TERPANJANG. Return (kategori, apakah_sama_persis, keyword_cocok)."""
    name = " ".join(item_name.lower().split())
    head = _PURPOSE_RE.split(name, maxsplit=1)[0]
    kw_map: dict[str, str] = {}
    for cat, keywords in categories.get(tx_type, {}).items():
        for kw in keywords:
            kw_map.setdefault(kw.lower(), cat)

    if name in kw_map:
        return kw_map[name], True, name
    if head in kw_map:
        return kw_map[head], False, head
    for prefix in _HEAD_PREFIXES:
        if (head == prefix or head.startswith(prefix + " ")) and prefix in kw_map:
            return kw_map[prefix], False, prefix

    # "dp/pelunasan jasa pindahan" mengikuti jasanya, bukan dianggap utang
    first, _, rest = head.partition(" ")
    if first in ("dp", "pelunasan", "termin") and rest:
        cat, _, matched_kw = match_category_by_keyword_detail(rest, tx_type, categories)
        if cat:
            return cat, False, matched_kw

    padded = f" {head} "
    hits = [kw for kw in kw_map if f" {kw} " in padded]
    if not hits:
        return None, False, None
    # paling banyak kata, lalu paling panjang, lalu paling depan (kata inti bahasa Indonesia ada di depan)
    best = max(hits, key=lambda kw: (len(kw.split()), -padded.find(f" {kw} "), len(kw)))
    return kw_map[best], False, best


def match_category_by_keyword(item_name: str, tx_type: str, categories: dict) -> tuple[str | None, bool]:
    """Cocokkan keyword dengan frasa TERPANJANG. Return (kategori, apakah_sama_persis)."""
    cat, exact, _ = match_category_by_keyword_detail(item_name, tx_type, categories)
    return cat, exact


def _category_guide_text(tx_type: str, names: list[str], categories: dict, items: list[str]) -> str:
    """Daftar kategori berisi arti dan contoh keyword (yang mirip dengan item didahulukan)."""
    item_words = {w for name in items for w in name.lower().split()}
    lines = []
    for cat in names:
        keywords = categories.get(tx_type, {}).get(cat, [])
        ranked = sorted(keywords, key=lambda kw: not (set(kw.split()) & item_words))
        desc = CATEGORY_GUIDE.get(tx_type, {}).get(cat, "")
        examples = ", ".join(ranked[:CATEGORY_HINT_LIMIT])
        lines.append(f"- {cat}: {desc}. Contoh: {examples}")
    return "\n".join(lines)


def _generate_json(prompt: str, provider: str | None, max_retries: int = 2) -> dict:
    """Kirim satu prompt ke provider aktif dan kembalikan JSON-nya."""
    resolved, model = _resolve_provider(provider)
    headers = {"Content-Type": "application/json"}

    if resolved == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "isi_api_key_google_ai_studio_kamu":
            raise RuntimeError("GEMINI_API_KEY belum diisi di file .env.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers["x-goog-api-key"] = api_key
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
    elif resolved == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key or api_key == "isi_api_key_openrouter_kamu":
            raise RuntimeError("OPENROUTER_API_KEY belum diisi di file .env.")
        base_url = os.getenv("OPENROUTER_BASE_URL", "").strip() or "https://openrouter.ai/api/v1"
        url = f"{base_url.rstrip('/')}/chat/completions"
        headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
    else:
        base_url = os.getenv("OLLAMA_BASE_URL", "").strip() or "http://localhost:11434"
        url = f"{base_url.rstrip('/')}/api/chat"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_ctx": 8192},
        }

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if resolved == "gemini":
                raw = body["candidates"][0]["content"]["parts"][0]["text"]
            elif resolved == "openrouter":
                raw = body["choices"][0]["message"]["content"]
            else:
                raw = body["message"]["content"]
            return json.loads(_extract_json_text(raw))
        except (TimeoutError, urllib.error.URLError) as e:
            code = getattr(e, "code", None)
            if attempt < max_retries and code in (None, 429, 500, 502, 503, 504):
                time.sleep((2, 5, 10)[min(attempt, 2)])
                continue
            raise RuntimeError(f"Gagal klasifikasi kategori ({model}): {e}") from e
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
            raise RuntimeError(f"Format respons kategori tidak sesuai ({model}): {e}") from e
    raise RuntimeError("Gagal klasifikasi kategori.")


def classify_categories_batch(
    items: list[dict],
    categories: dict | None = None,
    provider: str | None = None,
) -> list[str | None]:
    """Klasifikasikan banyak item sekaligus.

    items: [{"name": "cat rangka besi", "type": "expense", "sentence": "beli cat rangka besi 50rb"}]
    Hasil None berarti AI gagal/tidak menjawab (pakai hasil offline sebagai cadangan).
    """
    categories = categories or load_categories()
    out: list[str | None] = [None] * len(items)

    for tx_type in ("expense", "income"):
        names = list(categories.get(tx_type, {}))
        if not names:
            continue
        todo: list[int] = []
        for i, item in enumerate(items):
            if item["type"] != tx_type:
                continue
            cat, exact = match_category_by_keyword(item["name"], tx_type, categories)
            if exact:
                out[i] = cat  # sudah terdaftar persis: jangan biarkan AI mengubahnya
            else:
                todo.append(i)

        kind = "PEMASUKAN (uang masuk ke kita)" if tx_type == "income" else "PENGELUARAN (uang keluar dari kita)"
        for start in range(0, len(todo), CATEGORY_BATCH_SIZE):
            chunk = todo[start : start + CATEGORY_BATCH_SIZE]
            data = [
                {"id": i, "item": items[i]["name"], "kalimat": items[i].get("sentence") or items[i]["name"]}
                for i in chunk
            ]
            prompt = (
                "Kamu mengklasifikasikan transaksi aplikasi pencatatan keuangan orang Indonesia "
                "(pribadi dan usaha kecil). Teks sering berisi singkatan (mkn=makan, bli=beli, utk/bt=untuk).\n"
                f"Semua item berikut adalah {kind}.\n\n"
                "Daftar kategori:\n"
                f"{_category_guide_text(tx_type, names, categories, [items[i]['name'] for i in chunk])}\n\n"
                f"{CATEGORY_RULES}\n\n"
                "Contoh di daftar hanya petunjuk; item baru tetap diklasifikasikan menurut arti kategori. "
                "Field \"kalimat\" adalah konteks, yang diklasifikasikan hanya field \"item\".\n"
                "Salin nama kategori persis seperti di daftar.\n"
                'Balas HANYA JSON: {"results": [{"id": 0, "category": "..."}]}\n\n'
                f"Data: {json.dumps(data, ensure_ascii=False)}"
            )
            try:
                rows = _generate_json(prompt, provider).get("results", [])
            except (RuntimeError, AttributeError):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                idx, cat = row.get("id"), str(row.get("category", "")).strip()
                if idx in chunk and (cat in names or cat == "Lainnya"):
                    out[idx] = cat
    return out


def classify_category_with_llm(
    item_name: str,
    tx_type: str,
    available_categories: list[str],
    provider: str | None = None,
    sentence: str | None = None,
) -> str:
    """Minta LLM memilih kategori terbaik. Isi `sentence` dengan kalimat asli agar konteksnya terbaca."""
    all_categories = load_categories()
    typed = all_categories.get(tx_type, {})
    categories = {tx_type: {cat: typed.get(cat, []) for cat in available_categories}}
    item = {"name": item_name, "type": tx_type, "sentence": sentence}
    try:
        result = classify_categories_batch([item], categories, provider)[0]
    except RuntimeError:
        result = None
    if result is None or result == "Lainnya":
        fallback, _ = match_category_by_keyword(item_name, tx_type, categories)
        result = result or fallback
    return result if result in available_categories else "Lainnya"