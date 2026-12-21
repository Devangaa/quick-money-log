# Quick-Log Finance Model

Sistem ekstraksi entitas transaksi keuangan berbahasa Indonesia dari kalimat bebas menggunakan **Conditional Random Fields (CRF)** dengan dukungan koreksi berbantuan LLM (**Ollama** lokal atau **Gemini API**).

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![sklearn-crfsuite](https://img.shields.io/badge/sklearn--crfsuite-CRF-22c55e?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Rich](https://img.shields.io/badge/Rich-Terminal_UI-16a34a?style=for-the-badge)
![Questionary](https://img.shields.io/badge/Questionary-CLI_Menu-15803d?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-qwen2.5%3A1.5b-111827?style=for-the-badge&logo=ollama&logoColor=white)
![Gemini API](https://img.shields.io/badge/Gemini_API-Flash_Lite-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)

## Cara Kerja

1. **Normalisasi Token** (`src/cli.py`, `data/slang_map.json`)
   Input kalimat dipecah per kata, tanda baca di tepi token dibersihkan, dan singkatan atau typo yang terdaftar di `data/slang_map.json` diubah ke bentuk baku sebelum diproses.
2. **Ekstraksi Fitur & Pelabelan CRF** (`src/features.py`, `src/train.py`)
   Setiap token diekstrak fiturnya (bentuk kata, akhiran, pola nominal rupiah, kamus kata kunci pemasukan/pengeluaran/kata pengisi, serta konteks 2 kata sebelum dan sesudahnya). Model `sklearn-crfsuite` memprediksi urutan label BIO untuk seluruh kalimat.
3. **Koreksi & Pembelajaran Berkelanjutan** (`src/llm_helper.py`, `data/learned_examples.json`)
   Hasil prediksi CRF dapat langsung disimpan, dilewati, dikoreksi manual, atau dikirim ke Ollama/Gemini untuk perbaikan ejaan dan pelabelan ulang. Data yang dikonfirmasi disimpan ke `data/learned_examples.json` (dengan pengecekan duplikat pola dan kemiripan typo), lalu model CRF dilatih ulang otomatis.

## Skema Label BIO

| Label | Keterangan |
| :--- | :--- |
| `B-EXP` | Kata pertama nama pengeluaran |
| `I-EXP` | Kata lanjutan nama pengeluaran |
| `B-INC` | Kata pertama sumber pemasukan |
| `I-INC` | Kata lanjutan sumber pemasukan |
| `B-AMT` | Nominal uang (`15rb`, `20k`, `50000`, `1,5jt`) |
| `O` | Kata pengantar, waktu, lokasi, atau kata hubung |

## Struktur Proyek

```text
model/
├── data/
│   ├── raw_examples.json       # Dataset latih utama (1.000 kalimat)
│   ├── test_cases.json         # Dataset uji evaluasi (400 kalimat)
│   ├── learned_examples.json   # Data tambahan dari feedback CLI
│   └── slang_map.json          # Kamus normalisasi singkatan dan typo
├── models/
│   └── crf_quicklog.joblib     # Hasil model CRF terlatih (diabaikan Git)
├── src/
│   ├── features.py             # Ekstraksi fitur token dan konteks CRF
│   ├── train.py                # Pelatihan dan laporan evaluasi model
│   ├── llm_helper.py           # Integrasi koreksi Ollama dan Gemini API
│   └── cli.py                  # Antarmuka CLI interaktif
├── .env.example                # Contoh konfigurasi environment
├── pyproject.toml              # Konfigurasi entry point perintah quicklog
├── quicklog.cmd                # Launcher cepat untuk Windows CMD/PowerShell
└── requirements.txt            # Daftar dependensi Python
```

## Instalasi

Pastikan Python 3.10+ sudah terpasang, lalu jalankan perintah berikut dari root folder proyek:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install sklearn-crfsuite joblib python-dotenv scikit-learn rich questionary
pip install --no-deps -e .
```

Salin `.env.example` menjadi `.env` dan sesuaikan penyedia AI yang ingin digunakan:

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:1.5b

# Jika memakai Gemini API (ubah LLM_PROVIDER=gemini):
GEMINI_API_KEY=isi_api_key_anda
GEMINI_MODEL=gemini-3.5-flash-lite
```

Jika menggunakan Ollama lokal, pastikan Ollama sudah terpasang dan model sudah diunduh:

```powershell
ollama pull qwen2.5:1.5b
```

## Penggunaan

Jika `.venv` aktif:

```powershell
quicklog start    # Menjalankan CLI pencatatan interaktif
quicklog train    # Melatih ulang model dan menampilkan laporan evaluasi
```

Jika `.venv` belum diaktifkan di terminal Windows:

```powershell
.\quicklog start
.\quicklog train
```

Di dalam prompt `Catat >`:
- Ketik kalimat transaksi bebas (contoh: `beli bakso 15rb dan es teh 5rb`).
- Ketik `latih` untuk melatih ulang model dan melihat metrik evaluasi pada `data/test_cases.json`.
- Ketik `keluar` untuk menutup aplikasi.

## Evaluasi Model

Evaluasi menggunakan `data/test_cases.json` (400 kalimat, 4.081 token) dengan model yang dilatih pada 1.014 kalimat (`raw_examples.json` + `learned_examples.json`) menghasilkan:

- **Accuracy:** `0.981`
- **Macro Avg F1-Score:** `0.959`
- **Weighted Avg F1-Score:** `0.980`
