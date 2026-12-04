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

### CNN: satu skor per patch 32×32

Setelah data mentah tersedia, instal PyTorch di `.venv` yang sama (CUDA 12.8 untuk GPU NVIDIA yang mendukung):

```bash
uv pip install --python .venv/bin/python torch==2.8.0 --index https://download.pytorch.org/whl/cu128
.venv/bin/python -u patch_cnn.py --epochs 12
```

CNN menerima patch raster 32×32, stride 32, tanpa overlap. Patch tepi dipad sebagai NoData; hanya patch yang menyentuh wilayah studi diberi skor. Label positif berarti ada minimal satu piksel deteksi api dalam 16 hari setelah `input_end`; label negatif mensyaratkan ≥80% piksel dalam wilayah studi pada patch itu punya label diketahui. Patch dengan cakupan label kurang dan tanpa deteksi api diabaikan saat training dan scoring. Fitur raster, termasuk VCI dan `tsi_heat`, sama sumbernya dengan eksperimen piksel; tutupan lahan dienkode one-hot.

Train 2021–2024, validasi 2025 memilih epoch (AP) dan ambang (F1), lalu test 2026 memakai keduanya tanpa penyetelan ulang. Baseline pemeringkatan patch adalah proporsi piksel dengan deteksi api pada periode input. Skor CNN belum dikalibrasi.

Bobot tersimpan di `artifacts/models/patch_cnn.pt`. `artifacts/reports/patch_cnn/` berisi metrik, GeoTIFF tiap periode test (satu sel keluaran = 32×32 piksel sumber), dan dua PNG tiga panel: label, skor, serta TP/FP/FN/TN. `--sample YYYYMMDD` memilih awal observasi untuk contoh PNG; periode test terakhir selalu ikut.

Run 12 epoch di RTX 3050, checkpoint terbaik epoch 6, ambang validasi 0,544.

| Split | Patch dinilai | AP CNN | AP deteksi api periode input | F1 CNN |
| --- | ---: | ---: | ---: | ---: |
| Validasi 2025 | 12.603 | 0,274 | 0,164 | 0,334 |
| Test 2026 | 11.440 | 0,743 | 0,573 | 0,694 |

Prevalensi patch positif berbeda antara validasi (1,83%) dan test (15,10%). AP ini hanya untuk label patch dan tidak sebanding langsung dengan tabel LightGBM per piksel di atas.

### Iterasi model patch

```bash
.venv/bin/python -u patch_experiment.py
```

Ukuran patch, label, horizon, dan split tahun tidak berubah. Eksperimen membandingkan CNN awal, CNN residual multiskala (mean/max pooling pada peta fitur 16×16, 8×8, dan 4×4), LightGBM berbasis statistik patch, serta tiga blend berbobot tetap pada skala logit. Booster memakai statistik raster, komposisi tutupan lahan, koordinat grid, aktivitas api pada patch tetangga 3×3 selama periode input, dan frekuensi historis 2015–2020. Semua kandidat dipilih berdasarkan AP gabungan patch-periode di validasi 2025; ambang F1 juga hanya dari validasi. Hanya kandidat terpilih yang dinilai ulang pada test historis 2026, yang sudah dipakai untuk melaporkan hasil CNN awal.

Metrik dan GeoTIFF kandidat terpilih disimpan terpisah di `artifacts/reports/patch_experiment/`; bobot, komponen terpilih, dan ambang di `artifacts/models/patch_experiment/`. `mean_window_ap_positive_windows` merata-ratakan AP antarperiode dengan minimal satu patch positif.

Pemenang: blend 25% CNN awal, 25% CNN multiskala, dan 50% booster (AP validasi 0,353; booster saja 0,345). Ambang 0,223 dipilih di validasi. Hasil pada 11.440 patch test berlabel:

| Metrik | CNN awal | Blend |
| --- | ---: | ---: |
| Average precision | 0,743 | 0,787 |
| AP rata-rata per periode berlabel positif | 0,485 | 0,545 |
| F1 | 0,694 | 0,721 |
| Recall | 69,85% | 82,29% |
| Precision | 68,97% | 64,23% |

Blend melewatkan 215 patch positif lebih sedikit, dengan tambahan 249 positif palsu. Skor belum dikalibrasi sebagai probabilitas; test 2026 adalah evaluasi retrospektif, bukan holdout baru.

### Model tunggal dengan fitur iklim dan riwayat api

```bash
.venv/bin/python -u patch_single.py
```

Eksperimen tanpa ensemble: bandingkan MLP konteks, CNN yang membaca piksel intra-patch, dan CNN yang membaca ringkasan patch bertetangga di grid; gunakan hanya satu checkpoint. Patch, label, horizon, dan split tahun tetap sama. Selain VCI, VHI, `tsi_heat` (TCI = `100 − tsi_heat`) dan stres ET/PET, konteks baru mencakup anomali musiman hujan dan kelembapan tanah terhadap 2015–2020, akumulasi hujan 32/64 hari, kelembapan tanah rata-rata/minimum 64 hari, dan deteksi api dari maksimum empat periode input terbaru beserta konteks tetangga. Akumulasi tidak menyambung periode yang hilang. Standardisasi konteks hanya memakai data train dan model menerima penanda fitur hilang.

Arsitektur, checkpoint, dan ambang dipilih pada validasi 2025. Metrik dan peta test 2026 di `artifacts/reports/patch_single/`; checkpoint tunggal di `artifacts/models/patch_single/model.pt`.

MLP konteks terpilih pada epoch 9 (AP validasi 0,333), di atas CNN intra-patch (0,330) dan CNN grid (0,305). Pada test historis 2026, AP naik dari 0,743 (CNN awal) ke 0,760 dan AP rata-rata per periode dari 0,485 ke 0,518. Pada ambang 0,493, F1 = 0,699, recall = 73,90%, precision = 66,30%. Model tunggal belum melampaui ensemble lama (AP 0,787; F1 0,721). Skor tidak dikalibrasi sebagai probabilitas dan belum diuji pada holdout waktu yang baru.

### Eksperimen arXiv: embedding fitur numerik

```bash
.venv/bin/python -u patch_single.py --paper
```

Mengadaptasi [On Embeddings for Numerical Features in Tabular Deep Learning](https://arxiv.org/abs/2203.05556) dan blok residual dari [Revisiting Deep Learning Models for Tabular Data](https://arxiv.org/abs/2106.11959). Dua kandidat: encoding *piecewise linear* dengan batas kuantil yang dipadatkan di ekor distribusi, dan basis sinus/kosinus yang frekuensinya dipelajari. MLP konteks sebelumnya dilatih ulang sebagai kontrol dengan fitur dan split yang sama. Kuantil dipelajari hanya dari train, tanpa NoData. Setiap kandidat memakai satu network; hanya pemenang AP validasi yang diekspor. Metrik/peta di `artifacts/reports/patch_paper/`, checkpoint tunggal di `artifacts/models/patch_paper/model.pt`.

| Model tunggal | AP validasi 2025 | AP test 2026 | F1 test | Precision test | Recall test |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP konteks | 0,333 | 0,760 | 0,699 | 66,30% | 73,90% |
| Residual + PLE | 0,338 | — | — | — | — |
| Residual + embedding periodik | 0,344 | 0,777 | 0,709 | 71,20% | 70,66% |

Pemenang epoch 5, ambang validasi 0,601. Dibanding MLP konteks, model periodik menghasilkan 155 positif palsu lebih sedikit dan melewatkan 56 patch positif tambahan pada ambang masing-masing. AP rata-rata per periode dengan kebakaran naik dari 0,518 ke 0,545; AP gabungan masih di bawah ensemble lama (0,787). Perbandingan membandingkan paket arsitektur, bukan ablation yang memisahkan efek encoding dari blok residual. Test 2026 tetap evaluasi historis dan skor belum dikalibrasi.

### Robustness: NoData dan kelas positif langka

```bash
.venv/bin/python -u patch_single.py --robust
```

Keempat kandidat memakai backbone residual periodik yang sama: BCE berbobot sebagai kontrol, [Focal Loss](https://arxiv.org/abs/1708.02002) (`gamma=2`), dan masing-masing dengan remasking. Semua kandidat mengabaikan label tidak diketahui dan memakai bobot positif `sqrt(n_negatif / n_positif)` dari train. Statistik band tanpa piksel valid ditandai hilang, bukan nol fisik. Adaptasi [ReMasker](https://arxiv.org/abs/2309.13793) menutup kelompok NDVI, LST, atau ET/PET beserta indeks turunannya saat training; loss tambahan merekonstruksi hanya statistik yang semula diketahui lalu disembunyikan. Head rekonstruksi tidak dipakai untuk inferensi; tidak ada model imputasi terpisah atau ensemble.

Checkpoint tiap kandidat dipilih dengan AP validasi natural. Pemilihan kandidat memakai `0,8 × AP natural + 0,2 × AP outage` di validasi, dengan ambang F1 dari kondisi natural. Stress test outage menutup NDVI, LST, ET/PET dan turunannya sekaligus; hujan, kelembapan, tutupan lahan dan riwayat api tetap tersedia. Slice natural *low coverage* berarti NDVI atau LST tersedia di kurang dari 50% piksel patch. Laporan membandingkan pemenang dengan kontrol BCE pada input natural dan simulasi. Metrik dan peta di `artifacts/reports/patch_robust/`, checkpoint tunggal di `artifacts/models/patch_robust/model.pt`.

Terpilih **BCE berbobot + remasking**, epoch 5, ambang validasi 0,624. Skor seleksi validasi 0,3412 vs 0,3404 kontrol. Focal saja (0,3340) dan focal + remasking (0,3302) tidak dipilih.

| AP test 2026 | Kontrol BCE | BCE + remasking |
| --- | ---: | ---: |
| Natural, semua patch | 0,772 | 0,760 |
| Outage simulasi, semua patch | 0,751 | 0,760 |
| Natural, NDVI/LST low coverage (4.165 patch) | 0,770 | 0,761 |
| Outage simulasi pada slice low coverage | 0,747 | 0,760 |

Remasking menstabilkan AP saat outage simulasi, tetapi bukan pengganti model periodik sebelumnya untuk input natural (AP 0,777 dan F1 0,709, vs 0,760 dan 0,680). Train memiliki 1.783 patch positif dan 46.915 negatif; validation/test tidak di-resample. Outage bukan observasi lapangan dan hasil belum diuji pada holdout baru.

### Model temporal: sLSTM, TSMixer, dan dense lag

```bash
.venv/bin/python -u patch_temporal.py
```

Tiga encoder ringkas dibandingkan dengan kontrol residual periodik tanpa riwayat sekuensial eksplisit. Encoder membaca delapan slot 16 hari hingga cutoff (maksimum 128 hari), termasuk ringkasan cuaca, vegetasi, stres ET/PET, dan deteksi api yang sudah tersedia. Slot kosong tetap pada posisi waktunya dan diberi penanda NoData. Normalisasi hanya dari train. Setiap model temporal menggabungkan satu representasi sekuens dengan konteks patch dalam satu jaringan dan satu head, bukan ensemble. Loss tetap BCE berbobot; label tidak diketahui tidak dilatih.

- [xLSTM](https://arxiv.org/abs/2405.04517) / [xLSTMTime](https://arxiv.org/abs/2407.10240): adaptasi satu sel sLSTM dengan gerbang eksponensial dan normalisasi memori, bukan implementasi xLSTM penuh.
- [TSMixer](https://arxiv.org/abs/2303.06053): satu blok ringan yang mencampur langkah waktu dan kanal secara terpisah.
- [JustDense (2025)](https://arxiv.org/abs/2508.09153): ablasi sederhana yang mengganti mixer dengan MLP atas lag berurutan.

Arsitektur dan checkpoint dipilih dengan AP validasi 2025, ambang dengan F1 validasi. Hanya pemenang dievaluasi pada test historis 2026. Output tetap satu skor per patch 32×32 untuk 16 hari setelah akhir observasi. Laporan/peta di `artifacts/reports/patch_temporal/` dan checkpoint di `artifacts/models/patch_temporal/model.pt`.

| Kandidat tunggal | AP validasi 2025 | AP test 2026 | AP rata-rata per periode positif | F1 test |
| --- | ---: | ---: | ---: | ---: |
| Residual periodik (kontrol) | 0,3443 | 0,7774 | 0,5450 | 0,7093 |
| sLSTM | 0,3503 | 0,7750 | 0,5500 | 0,7085 |
| TSMixer ringan | 0,3387 | — | — | — |
| Dense lag | 0,3376 | — | — | — |

Metrik test kontrol berasal dari eksperimen `--paper` sebelumnya. sLSTM terpilih pada epoch 6; ambang validasi 0,653 menghasilkan 22 TP tambahan dan 44 FP tambahan terhadap kontrol. Kenaikan kecil pada ranking per periode tidak diikuti kenaikan AP gabungan. Pertahankan kontrol periodik untuk AP gabungan; hasil belum diuji di luar test historis 2026.

### Model tunggal: kedekatan api, kekeringan, dan data 2018–2024

```bash
.venv/bin/python -u patch_front.py
```

Satu jaringan residual periodik menerima fitur lama serta jarak ke patch dengan deteksi api, densitas api pada tiga radius (dinormalisasi terhadap cakupan observasi), empat slot fitur front api hingga cutoff, dan proporsi piksel dengan kondisi vegetasi, suhu, stres ET/PET, atau neraca air yang buruk. Tidak ada pengisian celah waktu dari masa depan. Semua kandidat memakai referensi 2015–2017 untuk klimatologi dan frekuensi api; ET/PET MOD16A2GF dan turunannya ditandai hilang sebelum 2021 untuk menghindari gap-filling retrospektif.

Bandingkan empat resep: train 2021–2024, train 2018–2024, train tambahan dengan [Smooth-AP](https://arxiv.org/abs/2007.12163) sebagai loss pendamping BCE, dan train tambahan dengan bobot 0,45 untuk sampel sebelum 2021. Standardisasi memakai periode train saja. Pilih satu resep dan checkpoint dengan AP validasi 2025; pilih ambang dengan F1 validasi. Peta, metrik, dan checkpoint disimpan di `artifacts/reports/patch_front/` dan `artifacts/models/patch_front/`.

Uji pembanding `patch_front.py --recent-reference` mempertahankan data latih 2021–2024 dan klimatologi 2015–2020. Kandidatnya: kontrol periodik BCE, Smooth-AP dengan fitur kontrol, Smooth-AP dengan fitur front api, dan Smooth-AP dengan kuantil regional p10/p50/p90 dari kondisi yang diamati pada cutoff. Artefak pembanding di `artifacts/reports/patch_front_recent/` dan `artifacts/models/patch_front_recent/`.

| Model tunggal | AP validasi 2025 | AP test 2026 | AP per periode positif | F1 test |
| --- | ---: | ---: | ---: | ---: |
| Residual periodik lama | 0,344 | **0,777** | 0,545 | **0,709** |
| sLSTM lama | 0,350 | 0,775 | **0,550** | 0,708 |
| 2018–2024 + front api + Smooth-AP | 0,323 | 0,748 | 0,549 | 0,681 |
| 2021–2024 + kuantil regional + Smooth-AP | **0,364** | 0,751 | 0,546 | 0,685 |

Data train tambahan menaikkan jumlah positif dari 1.783 menjadi 4.274, tetapi tidak mengalahkan kontrol. Kuantil regional membantu validasi tetapi tidak terbawa ke test. Prevalensi positif berubah dari 1,83% di validasi menjadi 15,10% di test, sehingga validasi satu tahun tidak cukup untuk menjamin peningkatan lintas musim. Rekomendasi default tanpa ensemble tetap checkpoint periodik `artifacts/models/patch_paper/model.pt` untuk AP gabungan; sLSTM sedikit lebih baik untuk ranking per periode.

Diagnostik terpisah pada 9.189 patch-periode yang berlabel non-api saat input dan punya label target diketahui (577 positif di target): AP periodik 0,442, sLSTM 0,449, front data tambahan 0,378, dan kuantil regional 0,411. Slice ini mengurangi pengaruh persistensi, tetapi bukan ground truth lokasi penyalaan baru.

### Segmentasi U-Net dan peta per provinsi

```bash
.venv/bin/python -u patch_segmentation.py --sample 20260728
```

Model tunggal menerima petak raster 32×32, mengeluarkan skor per piksel sumber, dan merakit peta pada grid asli. Empat piksel di tiap sisi petak menyediakan konteks; hanya pusat 24×24 yang ditulis. Tiap piksel diprediksi sekali, tanpa voting atau smoothing. Piksel target `255` dan piksel di luar wilayah diabaikan saat training dan evaluasi. Train memakai semua tile dengan deteksi api dan sampel tile negatif, plus BCE berbobot untuk ketimpangan kelas piksel. Validasi/test memakai semua piksel berlabel.

Epoch dan ambang F1 dipilih di validasi 2025 pada histogram skor 2.048 bin. Test 2026 dihitung per piksel, baik gabungan Kalimantan maupun per provinsi. Target adalah deteksi MODIS pada interval `[input_end, input_end + 16 hari)`, bukan luas poligon terbakar atau probabilitas terkalibrasi. AP per piksel tidak sebanding langsung dengan AP klasifikasi patch.

`artifacts/reports/patch_segmentation/` berisi GeoTIFF `risk_*.tif` (skor kontinu) dan `segment_*.tif` (0/1; NoData 255) untuk setiap periode uji, `metrics.json`, serta PNG seluruh Kalimantan dan lima provinsi untuk periode `--sample`. Panel tengah menyorot **1% piksel dengan skor tertinggi di wilayah yang ditampilkan** untuk prioritas pemantauan; bukan klasifikasi atau luas terbakar. Panel kanan memakai ambang tetap dari validasi. Jalankan `patch_segmentation.py --render-only --sample YYYYMMDD` untuk menggambar tanggal lain dari GeoTIFF yang sudah dibuat. Checkpoint: `artifacts/models/patch_segmentation/model.pt`.

Pada 19 periode test, U-Net mencapai AP piksel 0,0790 (baseline deteksi api sebelumnya: 0,0481). Pada ambang 0,9209 dari validasi, precision 21,13% dan recall 2,82%; mask biner terlalu konservatif untuk dipakai sebagai alarm. Untuk contoh target 13–28 Agustus 2026, mewarnai seluruh tile positif dari model patch lama akan menandai 263.028 dari 536.584 piksel; mask U-Net hanya menandai 625 piksel, sementara MODIS mendeteksi 5.595. Ini ilustrasi beda skala keluaran dan ambang, bukan pengukuran peningkatan recall. Gunakan skor kontinu untuk pemeringkatan; resolusi tidak lebih halus dari grid sumber sekitar 1 km.

Dengan anggaran pemantauan 1% piksel berperingkat tertinggi se-Kalimantan tiap periode, model mencakup 5.028 dari 30.373 deteksi MODIS (16,55%) di test. Ini berbeda dari recall mask biner. Metrik provinsi memakai ambang validasi yang sama, bukan memilih ulang per provinsi.

### Prioritas pemantauan dua skala: 16×16 vs 32×32

```bash
.venv/bin/python -u patch_hierarchy.py --sample 20260728
```

Satu jaringan menghasilkan skor **patch** dan skor **piksel** untuk `[input_end, input_end + 16 hari)`. Encoder CNN dan embedding statistik patch dipakai bersama; kandidat temporal menambahkan sLSTM dengan delapan slot masukan historis, tanpa mengisi celah dari masa depan. Head patch belajar label “minimal satu deteksi MODIS”; head piksel memakai mask asli dan loss pemeringkatan di dalam patch positif. Kelas langka dibobot dari train; label 255 tidak dianggap negatif.

Empat kandidat (16/32 piksel × dengan/tanpa sLSTM) dipilih hanya di validasi 2025. Tujuan pemilihan adalah jumlah deteksi yang tercakup pada anggaran **32.768 piksel luas patch nominal** (128 patch 16×16 atau 32 patch 32×32) dan **2.048 piksel untuk inspeksi** per periode. Ukuran anggaran kedua sama untuk semua kandidat. Test historis 2026 hanya menghitung model terpilih dan membandingkan U-Net lama dengan dua aturan: anggaran yang sama di kedua tingkat (ranking patch = maksimum skor piksel), atau langsung memilih piksel tanpa membatasi sebaran patch.

`artifacts/reports/patch_hierarchy/` berisi GeoTIFF skor patch, skor piksel dan mask prioritas, `metrics.json` (termasuk kontribusi lima provinsi), serta peta contoh. Peta menampilkan kotak terpilih sebagai garis tipis dan hanya menyorot piksel yang masuk anggaran; sorotan tidak berarti area terbakar. Checkpoint tunggal ada di `artifacts/models/patch_hierarchy/model.pt`.

| Kandidat | Epoch terpilih | Deteksi tercakup di validasi |
| --- | ---: | ---: |
| 16×16, spasial | 6 | 344 / 822 (41,85%) |
| 16×16, sLSTM | 10 | 349 / 822 (42,46%) |
| 32×32, spasial | 5 | 361 / 822 (43,92%) |
| 32×32, sLSTM | 5 | 376 / 822 (45,74%) |

Pemenang 32×32 + sLSTM mencakup **2.611/30.373 (8,60%)** deteksi pada test dengan 2.048 piksel per periode. U-Net lama mencakup 2.533 (8,34%) pada batas dua tingkat yang sama, atau 2.566 (8,45%) tanpa batas patch. Kenaikan ini khusus anggaran tersebut: AP piksel turun dari 0,0790 ke 0,0626 dan AP patch 32×32 dari 0,7774 (residual periodik lama) ke 0,6634. Anggaran nasional juga tidak menjamin pemerataan: pada test, Kalimantan Utara tidak punya deteksi tercakup (0/229). Belum ada evaluasi pada tahun baru; peta dipakai untuk urutan prioritas, bukan alarm atau estimasi luas kebakaran.

### Target alternatif: beban deteksi per zona dalam 16 hari

```bash
.venv/bin/python -u patch_burden.py --sample 20260728
```

Target regresi adalah **jumlah piksel unik berlabel api MODIS** selama `[input_end, input_end + 16 hari)` dalam zona grid 32×32 yang dipotong menurut batas provinsi. Zona di perbatasan dibagi, bukan dihitung ganda. Ini berbeda dari label biner “ada api”: satu dan seratus deteksi tidak lagi dianggap sama. Nilai ini bukan jumlah kejadian api, luas terbakar, atau prediksi lokasi di dalam zona. Peta menampilkan jumlah prediksi per 1.000 piksel zona agar zona tepi yang lebih kecil dapat dibandingkan.

Model memakai statistik raster dan fitur terbitan, cakupan NoData, komposisi tutupan lahan, klimatologi 2015–2017, dan lag deteksi sampai empat periode terdahulu. ET/PET gap-filled sebelum 2021 tidak dipakai sebagai prediktor. Zona dengan cakupan label target kurang dari 80% tidak masuk training maupun metrik. Saat training, likelihood memakai cakupan target sebagai exposure, sedangkan inferensi tidak membutuhkan cakupan target. Loss Poisson dan binomial negatif (terinspirasi [DeepAR](https://arxiv.org/abs/1704.04110), bukan replikasi DeepAR) dibandingkan pada satu jaringan residual periodik, dengan atau tanpa offset persistensi-musiman.

Resep dan epoch dipilih dengan rata-rata deviance relatif terhadap persistensi pada dua fold maju (validasi 2023 dan 2025). Model terpilih kemudian dilatih ulang dengan data sampai 2025 dan dievaluasi pada 2026. Baseline persistensi memakai beban saat periode input; jika data sebelumnya tidak cukup, pakai klimatologi musiman. Tidak ada ensemble. Deviasi Poisson, MAE, dan hasil per provinsi tersimpan di `artifacts/reports/patch_burden/metrics.json`; `zone_forecasts.csv` berisi prediksi jumlah dan cakupan label, `zones.tif` berisi ID zona, dan GeoTIFF `density_*.tif` menyimpan **densitas zona**, bukan skor piksel. Checkpoint tunggal: `artifacts/models/patch_burden/model.pt`.

Model Poisson langsung terpilih (epoch 3): deviance rata-rata dua fold **32,9% lebih rendah** dari persistensi. Pada test 2026 terdapat 703 zona per periode, dengan 13.185 zona-periode memenuhi cakupan label dari 19 periode.

| Test 2026 (lebih rendah lebih baik) | Persistensi | Klimatologi | Model Poisson |
| --- | ---: | ---: | ---: |
| Deviance Poisson per zona | 6,533 | 6,643 | 4,007 |
| MAE jumlah deteksi per zona | 2,350 | 2,027 | 1,849 |
| MAE total Kalimantan per periode | 1.160,5 | 1.093,5 | 902,2 |

Deviance per zona juga lebih kecil daripada persistensi di semua provinsi, tetapi MAE total Kalimantan Timur tidak. Pada zona yang dapat dinilai, model mengestimasi 15.281 deteksi, sementara MODIS mencatat 30.347 (undercount 49,6%). Angka ini tidak menjamin ketepatan prakiraan beban absolut atau saat musim ekstrem; gunakan untuk prioritas relatif. Metrik regresi ini tidak bisa dibandingkan langsung dengan AP klasifikasi/segmentasi. Tahun test 2026 sudah dipakai untuk eksperimen sebelumnya; belum ada konfirmasi pada tahun baru.

### Beban deteksi dari citra: CNN 32×32

```bash
.venv/bin/python -u patch_burden_image.py --sample 20260728
```

Target, cakupan label minimum 80%, 703 zona, dan horizon 16 hari sama dengan eksperimen regresi sebelumnya. Satu jaringan menggabungkan CNN pada patch multiband yang dipotong menurut batas provinsi dengan embedding fitur kontekstual. Sentinel NoData pada citra dan indikator missing pada statistik dipertahankan. Loss Poisson dibandingkan pada tiga resep: per zona saja, ditambah loss agregat provinsi dan Kalimantan, serta varian agregat dengan offset deteksi periode input. Prediksi provinsi merupakan penjumlahan zona, bukan model tambahan.

Resep/epoch dipilih berdasarkan 70% deviance zona dan 30% MAE total Kalimantan, keduanya dinormalisasi terhadap persistensi lalu dirata-ratakan di validasi maju 2023 dan 2025. Model dipasang ulang sampai 2025 dan dievaluasi pada test historis 2026 tanpa memilih ulang. Metrik mencakup deviance Poisson, MAE per zona, MAE total per periode, bias total, dan recall pada anggaran pemantauan tetap. Anggaran **maksimum 10% luas grid Kalimantan** per periode menggunakan densitas prakiraan, memilih zona utuh sebelum melihat target. Recall zona tanpa deteksi pada input dihitung terpisah (bukan bukti lokasi penyalaan baru).

`artifacts/reports/patch_burden_image/` memuat metrik, peta PNG, GeoTIFF densitas, dan CSV prediksi untuk 19 periode. CSV model `patch_burden` sebelumnya otomatis menjadi pembanding jika tersedia dan cocok. Checkpoint jaringan tunggal: `artifacts/models/patch_burden_image/model.pt`. Warna peta menunjukkan densitas per zona, bukan peringkat piksel intra-zona atau perimeter kebakaran.

CNN dengan loss zona saja menang di validasi (epoch 7; skor relatif 0,655, dibanding 0,671 untuk loss multiskala dan 0,729 untuk multiskala + offset lag).

| Test historis 2026 | Persistensi | Klimatologi | Model ringkasan | CNN citra |
| --- | ---: | ---: | ---: | ---: |
| Deviance Poisson per zona ↓ | 6,533 | 6,643 | 4,007 | **3,231** |
| MAE per zona ↓ | 2,350 | 2,027 | **1,849** | 1,923 |
| MAE total Kalimantan per periode ↓ | 1.160 | 1.093 | 902 | **705** |
| Deteksi tercakup dalam ≤10% area ↑ | 50,33% | 46,54% | 53,14% | **54,78%** |
| Recall pada zona tanpa deteksi input ↑ | 0,29% | **26,58%** | 10,65% | 8,88% |

CNN memprioritaskan 16.624 dari 30.347 deteksi (497 lebih banyak dari model ringkasan). Total prediksi 27.324, masih 10,0% di bawah observasi tetapi lebih dekat dibanding model ringkasan (49,6% di bawah). Pada MAE zona dan recall untuk zona tanpa deteksi input, CNN tidak mengalahkan semua baseline. Deviasi Poisson dan MAE dihitung hanya pada zona dengan label cukup; anggaran dipilih tanpa memakai cakupan target. Karena 2026 sudah pernah dipakai, hasil ini belum membuktikan skill di musim baru.

### Klasifikasi patch multiskala tanpa ensemble

```bash
.venv/bin/python -u patch_multiscale.py --sample 20260728
```

Kembali ke benchmark klasifikasi patch 32×32: satu skor apakah MODIS akan mendeteksi api di patch selama `[input_end, input_end + 16 hari)`. Input CNN merangkum blok 4×4 dengan rata-rata piksel valid dan fraksi cakupan terpisah, serta komposisi tutupan lahan. Ringkasan citra digabung di dalam satu jaringan dengan embedding periodik fitur konteks. Varian kedua menambahkan CNN dilatasi pada grid patch; varian ketiga menambahkan loss ranking hanya untuk pasangan positif-negatif dari jendela yang sama. Semua varian memakai BCE berbobot dari prevalensi train dan mengabaikan label tidak diketahui.

Resep dipilih dengan rata-rata `(AP + F1) / 2` pada validasi maju 2024 dan 2025. Normalisasi hanya dari train pada tiap fold, dan target train tidak melewati awal tahun validasi. Test 2026 memakai satu checkpoint dan ambang F1 dari fold 2025 tanpa penyetelan ulang. Artefak: `artifacts/reports/patch_multiscale/` (metrik, peta, dan GeoTIFF) dan `artifacts/models/patch_multiscale/model.pt`.

Varian **CNN tetangga tanpa loss ranking** terpilih (epoch 16, ambang 0,728). Perbandingan memakai 11.440 patch-periode berlabel yang sama:

| Test historis 2026 | AP | ROC-AUC | Precision | Recall | F1 | AP rata-rata per periode positif |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual periodik | 0,7774 | 0,9385 | 71,20% | 70,66% | 0,7093 | 0,5450 |
| CNN multiskala + tetangga | 0,7773 | 0,9415 | 69,47% | 74,02% | 0,7167 | 0,5476 |

Model baru melewatkan 58 patch positif lebih sedikit, dengan tambahan 68 alarm palsu. AP gabungan praktis tidak berubah. Bootstrap berpasangan atas 19 periode (2.000 resampel) memberi rentang persentil 95% untuk selisih F1 sebesar −0,0033 hingga +0,0226; kenaikan belum konsisten. Peta tetap menunjukkan skor per patch, bukan segmentasi piksel atau probabilitas terkalibrasi. Contoh `map_20260813.png` memprakirakan periode 13–28 Agustus 2026 dari observasi yang berakhir 13 Agustus. Tahun 2026 sudah berulang kali digunakan sebagai benchmark, bukan holdout baru.

Notebook [Kaggle NVIDIA T4](https://www.kaggle.com/code/anekazek/firewild-kalimantan-multiscale-cnn-t4) (privat) dan [sumber `.ipynb`](notebooks/04_modelling/firewild_kaggle_t4.ipynb). Aktifkan Internet dan accelerator T4. Notebook mengunduh revisi Hugging Face yang dipatok, melatih ulang hanya resep `neighborhood` tanpa ensemble, memilih epoch serta ambang dari validasi, dan mengekspor checkpoint, metrik, dan peta ke `/kaggle/working/artifacts`.
