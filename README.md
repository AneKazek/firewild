# firewild

Final Project Data Mining untuk memetakan kerawanan kebakaran di Kalimantan.

```text
firewild/
├── notebooks/
│   ├── 00_acquisition/      # Scraping dan pengambilan data satelit
│   ├── 01_initial-eda/      # EDA awal
│   ├── 02_preprocessing/    # Pembersihan data, label, dan patching
│   ├── 03_eda-after/        # EDA setelah preprocessing
│   └── 04_modelling/        # Training dan evaluasi
├── data/
│   ├── raw/                 # Data sumber
│   └── processed/           # Data siap dipakai notebook
├── artifacts/
│   ├── models/              # Bobot atau model hasil training
│   └── reports/             # Metrik, grafik, dan peta hasil riset
├── serving/
│   ├── api/                 # FastAPI untuk inferensi, jika diperlukan
│   └── streamlit/           # Antarmuka demo
└── docs/                    # Referensi, proposal, dan presentasi
```

Simpan notebook `.ipynb` dan dokumentasi di Git. Simpan dataset dan model hasil training di lokal atau penyimpanan bersama. Catat sumber, versi, dan cara memperoleh data di `docs/` agar anggota tim dapat menjalankan notebook dengan input yang sama.

Saat model siap, gunakan artefak dari `artifacts/models/` untuk demo Streamlit. Streamlit dapat memuat model langsung. Jika tim membutuhkan endpoint inferensi terpisah, letakkan FastAPI di `serving/api/` dan panggil endpoint itu dari Streamlit.

## Eksperimen risiko kebakaran 16 hari

Jalankan dari root repo dengan `uv`, `hf`, dan runtime OpenMP (`libgomp` di Linux):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
hf download anekazek/kalimantan-wildfire --type dataset \
  --revision 9de20aeb21d919f127427bfb02300d7a00259faa --local-dir data/raw

.venv/bin/python wildfire.py eda
.venv/bin/python wildfire.py preprocess
.venv/bin/python train_wildfire.py train
.venv/bin/python train_wildfire.py predict
.venv/bin/python -m unittest -v test_wildfire
```

- **Target**: probabilitas piksel terdeteksi aktif terbakar oleh MODIS pada interval `[input_end, input_end + 16 hari)`, dengan `input_end` batas eksklusif observasi input, bukan tanggal eksekusi. Mask `255` tidak diperlakukan sebagai negatif. GeoTIFF keluaran mengikuti grid data sumber dan memberi NoData di luar batas studi.
- **Fitur**: NDVI, LST, ET/PET, hujan, kelembapan tanah, IGBP kategorikal, proporsi gambut, dan riwayat area terbakar. VCI dan `tsi_heat` menormalkan NDVI dan LST terhadap min/max historis per piksel pada slot 16 hari ± satu slot; rentang yang terlalu kecil atau dukungan kurang dari enam observasi menghasilkan `NaN`. VHI = `(VCI + 100 - tsi_heat) / 2`; indeks stres evapotranspirasi = `1 - clip(ET/PET, 0, 1)`. Fitur lain: neraca hujan–PET, hujan kumulatif 32 hari, perubahan kelembapan tanah, musim, serta riwayat deteksi api per piksel dan sekitar 5×5 piksel. Lag sebelum cutoff tidak disambung jika ada jeda observasi. Nilai NoData fitur tetap `NaN` untuk LightGBM.
- **Split**: 2015–2020 hanya untuk klimatologi NDVI/LST dan frekuensi deteksi historis; ET/PET gap-filled periode ini tidak dilatih. Train 2021–2024 menyimpan semua positif dan sampel 2% negatif. Validasi 2025 memilih antara model dengan/tanpa deteksi api terkini dan mengalibrasi probabilitas, dengan bobot koreksi sampling. Metrik validasi dan test 2026 memakai semua label yang diketahui. Deteksi api terkini hanya mengambil mask periode input yang selesai pada cutoff, bukan mask target. Evaluasi test bersifat *walk-forward*: mask periode yang sudah lewat dapat digunakan untuk prediksi periode berikutnya.
- **Keluaran**: `artifacts/reports/eda.png`, `eda_windows.csv`, `eda_bands.csv`, `metrics.json`, `evaluation_windows.csv` dan `risk_<input_end>.tif`; model dan kalibrasi di `artifacts/models/`, klimatologi di `data/processed/reference.npz`. `predict` memakai observasi terakhir di manifest kecuali `--input-end YYYY-MM-DD` diberikan. Mask target periode yang diprediksi tidak dibaca.
- **Batasan**: deteksi aktif satelit bukan inventaris lengkap kebakaran; hasil dinilai di wilayah yang sama pada tahun berbeda. CHIRPS/ERA5 bersifat reanalisis, gambut memakai peta retrospektif, dan ketersediaan MODIS/land cover pada jam cutoff belum diverifikasi. Ini eksperimen retrospektif, bukan sistem peringatan operasional.

### Hasil snapshot

EDA mencakup 246 periode dengan grid EPSG:4326 beresolusi sekitar 1 km dan 536.584 sel dalam batas studi. Rata-rata periode kehilangan 36,7% NDVI dan 24,0% LST. Prevalensi label positif naik dari 0,0074% pada validasi 2025 menjadi 0,300% pada test 2026.

| Test 2026 (19 periode) | Average precision | Recall di 1% sel teratas | Recall di 5% sel teratas |
| --- | ---: | ---: | ---: |
| LightGBM dengan deteksi api terkini | 0,07332 | 17,02% | 40,95% |
| Deteksi api terkini saja | 0,04807 | 17,28% | 38,36% |
| Frekuensi historis saja | 0,02009 | 13,51% | 37,46% |
| Skor konstan | 0,00300 | 1,00% | 5,00% |

Top-k dihitung per periode pada sel dengan label diketahui. Model lebih baik untuk pemeringkatan secara keseluruhan, tetapi tidak mengungguli deteksi api terkini di top 1%. Brier score test lebih buruk dari probabilitas konstan (0,00343 vs 0,00300); jangan gunakan skornya sebagai probabilitas absolut untuk alarm.
