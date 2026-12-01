# firewild

Final Project Data Mining untuk memetakan kerawanan kebakaran di Kalimantan.

```text
firewild/
├── notebooks/
│   ├── 01_acquisition/      # Scraping dan pengambilan data satelit
│   ├── 02_preprocessing/    # Pembersihan data, label, dan patching
│   ├── 03_eda/              # Eksplorasi dan visualisasi data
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
