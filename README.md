# Quick-Log Finance Model

Sistem ekstraksi entitas transaksi keuangan berbahasa Indonesia dari kalimat bebas menggunakan **Conditional Random Fields (CRF)** dengan dukungan koreksi berbantuan LLM (**Ollama** lokal atau **Gemini API**).

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![sklearn-crfsuite](https://img.shields.io/badge/sklearn--crfsuite-CRF-22c55e?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Rich](https://img.shields.io/badge/Rich-Terminal_UI-16a34a?style=for-the-badge)
![Questionary](https://img.shields.io/badge/Questionary-CLI_Menu-15803d?style=for-the-badge)
![multilingual-e5-small](https://img.shields.io/badge/multilingual--e5--small-ONNX_int8-0f766e?style=for-the-badge)
![Gemini API](https://img.shields.io/badge/Gemini_API-Flash_Lite-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)

## Cara Kerja

1. **Normalisasi Token** (`src/cli.py`, `data/slang_map.json`)
   Input kalimat dipecah per kata, tanda baca di tepi token dibersihkan, dan singkatan atau typo yang terdaftar di `data/slang_map.json` diubah ke bentuk baku sebelum diproses.
2. **Ekstraksi Fitur & Pelabelan CRF** (`src/features.py`, `src/train.py`)
   Setiap token diekstrak fiturnya (bentuk kata, akhiran, pola nominal rupiah, kamus kata kunci pemasukan/pengeluaran/kata pengisi, konteks `±3` kata, serta fitur klausa seperti jarak ke nominal, `clause.has_dari`, `word.after_loc_prep`, `word.is_time_phrase`, dan `is_inc_lead`). Model `sklearn-crfsuite` memprediksi urutan label BIO, lalu `strip_leading_fillers` menggeser kata pengantar (`beli`, `bayar`, `terima`, `dapat`, `masuk`, dll.) ke `O`.
3. **Deteksi Non-Transaksi & Klasifikasi Kategori** (`src/classifiers.py`, `data/categories.json`)
   Model Intent (`intent_quicklog.joblib`, `TF-IDF + LogisticRegression`) menyaring obrolan biasa/rencana/pembatalan sebelum masuk ke CRF. Kategori item ditentukan secara berlapis: pencocokan kata kunci `categories.json`, `CategoryMLClassifier` offline berbasis **`multilingual-e5-small` fine-tune (`ONNX int8`)** di `models/category_onnx/`, dan fallback ke Gemini saat dipakai di CLI.
4. **Koreksi, Auto-Learn & Laporan HTML** (`src/llm_helper.py`, `src/report_template.html`)
   Saat Auto-Learn aktif (atau lewat menu manual per kata), prediksi yang ragu (`< 90%`) atau memuat kata baru diteruskan ke Ollama/Gemini dengan skema JSON berbatas `enum`, perbaikan BIO otomatis, dan penjagaan token nominal agar tidak hilang. Evaluasi (`quicklog test` / `quicklog train` / perintah `test` di CLI) otomatis menyimpan laporan HTML ke folder `testing/`.

## Skema Label BIO

| Label | Keterangan |
| :--- | :--- |
| `B-EXP` | Kata pertama nama pengeluaran |
| `I-EXP` | Kata lanjutan nama pengeluaran |
| `B-INC` | Kata pertama sumber pemasukan |
| `I-INC` | Kata lanjutan sumber pemasukan |
| `B-AMT` | Nominal uang (`15rb`, `20k`, `50000`, `1,5jt`) |
| `O` | Kata pengantar, waktu, lokasi, atau kata hubung |

## Evaluasi Model (`v11` – `v14`)

Hasil evaluasi offline pada 4 dataset uji terbaru (masing-masing 1.000 kalimat, model CRF + `multilingual-e5-small` ONNX int8):

| Dataset | CRF Accuracy | `B-EXP` F1 | `B-INC` F1 | Kategori (Total) | Akurasi Kategori Murni* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dataset_ner_keuangan_v11.json` | 88.5% | 0.782 | 0.831 | 66.5% (896/1.348) | **73.5%** |
| `dataset_ner_keuangan_v12.json` | 88.0% | 0.815 | 0.820 | 70.6% (950/1.345) | **79.0%** |
| `dataset_ner_keuangan_v13.json` | 87.0% | 0.788 | 0.757 | 70.9% (960/1.354) | **79.9%** |
| `dataset_ner_keuangan_v14.json` | **88.8%** | **0.821** | 0.807 | **76.5%** (1.035/1.353) | **83.3%** |

*\*Akurasi kategori murni dihitung pada item yang tipe transaksinya (`B-EXP`/`B-INC`) sudah terdeteksi benar oleh CRF.*

## Struktur Proyek

```text
model/
├── data/
│   ├── raw_examples.json       # Dataset latih utama (16.095 kalimat berlabel BIO & kategori)
│   ├── learned_examples.json   # Data tambahan dari Auto-Learn / koreksi CLI (1.810 kalimat berlabel kategori)
│   ├── test_cases/             # Kumpulan file uji evaluasi
│   ├── non_transactions.json   # Daftar kalimat non-transaksi untuk model Intent (55 entri)
│   ├── categories.json         # Kamus kategori pemasukan (7) & pengeluaran (13)
│   ├── keywords.json           # Kamus kata kunci, kata pengisi, safe_common_words & protected_words
│   └── slang_map.json          # Kamus normalisasi singkatan dan typo
├── models/
│   ├── category_onnx/          # Model kategori multilingual-e5-small fine-tune (ONNX int8: expense & income)
│   ├── crf_quicklog.joblib     # Hasil model CRF terlatih (diabaikan Git)
│   └── intent_quicklog.joblib  # Model Intent transaksi/non-transaksi (diabaikan Git)
├── testing/
│   └── .gitkeep                # Folder keluaran laporan HTML (isi .html diabaikan Git)
├── src/
│   ├── features.py             # Ekstraksi fitur token, klausa & strip_leading_fillers
│   ├── classifiers.py          # CategoryMLClassifier (ONNX int8 e5-small) & Intent model (TF-IDF + LogReg)
│   ├── train.py                # Pelatihan dengan progress bar, evaluasi & ekspor HTML
│   ├── eval_kategori.py        # Skrip evaluasi & fine-tune model kategori (multilingual-e5-small)
│   ├── export_onnx.py          # Skrip ekspor model kategori fine-tune ke ONNX int8
│   ├── report_template.html    # Template laporan evaluasi HTML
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
OLLAMA_MODEL=qwen3:1.7b
OLLAMA_THINK=false

# Jika memakai Gemini API (ubah LLM_PROVIDER=gemini):
GEMINI_API_KEY=isi_api_key_anda
GEMINI_MODEL=gemini-3.5-flash-lite
```

Jika menggunakan Ollama lokal, pastikan Ollama sudah terpasang dan model sudah diunduh:

```powershell
ollama pull qwen3:1.7b
```

## Penggunaan

Jika `.venv` aktif:

```powershell
quicklog start    # Menjalankan CLI pencatatan interaktif
quicklog train    # Melatih ulang model dan menampilkan laporan evaluasi
quicklog test     # Menguji model tersimpan pada test_cases.json tanpa training
quicklog help     # Menampilkan daftar perintah
```

Jika `.venv` belum diaktifkan di terminal Windows:

```powershell
.\quicklog start
.\quicklog train
.\quicklog test
.\quicklog help
```

Di dalam prompt `Catat >`:
- Ketik kalimat transaksi bebas (contoh: `beli bakso 15rb dan es teh 5rb`).
- Tekan `Alt+L` untuk toggle mode **Auto-Learn ON / Manual**.
- Tekan `Alt+M` untuk mengganti model AI pada Auto-Learn (**Ollama `qwen3:1.7b`** ↔ **Gemini**).
- Pada koreksi manual, label dipilih per kata lewat menu panah (prediksi CRF ditaruh paling atas; tekan Enter untuk menerima).
- Ketik `kategori` untuk melihat atau menambah kategori dan kata kunci.
- Ketik `latih` untuk melatih ulang model dengan progress bar dan melihat evaluasi pada `data/test_cases/`.
- Ketik `test` atau `uji` untuk mengevaluasi model tersimpan dan menghasilkan laporan HTML di `testing/`.
- Tekan `Ctrl+C` (atau ketik `keluar`) untuk menutup aplikasi.