# Firewild Kalimantan

FireWild memprediksi deteksi kebakaran oleh MODIS dalam **16 hari setelah periode observasi berakhir**. Model utama, **Patch Fire Sweep Encoder**, menggabungkan *temporal Transformer* dan *spatial CNN* untuk menghasilkan satu skor risiko per *patch* berukuran 32 × 32 piksel, tanpa *ensemble*.

## Penyiapan lingkungan

Jalankan perintah berikut dari direktori utama repositori. Lingkungan ini memerlukan `uv`, `hf`, dan pustaka OpenMP (`libgomp` pada Linux).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python torch==2.8.0 --index https://download.pytorch.org/whl/cu128
hf download anekazek/kalimantan-wildfire --type dataset \
  --revision 9de20aeb21d919f127427bfb02300d7a00259faa --local-dir data/raw
.venv/bin/python wildfire.py eda
```

## Arsitektur Patch Fire Sweep Encoder

<img src="docs/diagram-architecture-patchfire.svg" alt="Diagram arsitektur Patch Fire Sweep Encoder">

Setiap sel keluaran mewakili satu *patch* pada raster sumber, bukan satu piksel. Implementasi *encoder* terdapat di [`patch_fire_sweep.py`](patch_fire_sweep.py), sedangkan cabang CNN terdapat di [`patch_fire_field.py`](patch_fire_field.py).

## Hasil model utama dan pembanding

| Model | Keluarga | AP pada data uji | F1 pada data uji | Perintah setelah `.venv/bin/python -u` | Direktori artefak |
| --- | --- | ---: | ---: | --- | --- |
| Logistic Regression | *Linear model* | 0,6730 | 0,6281 | `patch_experiment.py --model logistic` | `patch_logistic` |
| LightGBM | *Gradient-boosted decision trees* | 0,7752 | 0,7220 | `patch_experiment.py --model lightgbm` | `patch_lightgbm` |
| Context MLP | *Feed-forward neural network* | 0,7605 | 0,6990 | `patch_single.py` | `patch_single` |
| sLSTM | *Recurrent neural network* | 0,7750 | 0,7085 | `patch_temporal.py` | `patch_temporal` |
| Patch Fire Sweep Encoder | *Spatial CNN* + *temporal Transformer* | **0,8017** | **0,7438** | `patch_fire_sweep.py` | `patch_fire_sweep_encoder` |

Tanpa opsi `--model`, `patch_experiment.py` melatih kedua *baseline* klasik secara terpisah. Setiap konfigurasi menyimpan metrik dan peta di `artifacts/reports/<nama>/` serta *checkpoint* di `artifacts/models/<nama>/`. *Checkpoint* PyTorch bernama `model.pt` dapat disertakan di Git. Dataset, artefak *baseline* klasik, dan laporan tetap tersimpan secara lokal.

## Menjalankan encoder

[Notebook Colab](notebooks/04_modelling/firewild_colab_encoder.ipynb) menggunakan revisi dataset yang sama. Setelah mengunduh dataset, pilih salah satu perintah berikut: latih model dari awal atau evaluasi ulang menggunakan *checkpoint* yang tersedia.

```bash
# Latih model dari awal
.venv/bin/python -u patch_fire_sweep.py --head encoder

# Evaluasi ulang di CPU tanpa melatih model
.venv/bin/python -u patch_fire_sweep.py --replay artifacts/models/patch_fire_sweep_encoder/model.pt
```

## Protokol evaluasi

- **Target.** Label positif menunjukkan setidaknya satu deteksi kebakaran dalam sebuah *patch* pada interval `[input_end, input_end + 16 hari)`. *Patch* tanpa deteksi diberi label negatif hanya jika label piksel diketahui pada sedikitnya 80% area *patch* yang berada di dalam wilayah studi. Label yang tidak diketahui tidak disertakan dalam evaluasi.
- **Metrik.** Data uji mencakup 19 periode pada 2026 dengan 11.440 pasangan *patch* dan periode berlabel, termasuk 1.728 pasangan positif. *Average precision* (AP) merupakan metrik utama. F1, *precision*, *recall*, dan jumlah alarm palsu dihitung pada ambang yang ditetapkan menggunakan data validasi.
- **Pembagian data.** Keempat *baseline* menggunakan data latih 2021–2024 dan data validasi 2025. Patch Fire Sweep Encoder menggunakan arsip yang lebih panjang, normalisasi pada setiap *fold*, dan kalibrasi berdasarkan empat musim validasi maju (2019, 2023, 2024, dan 2025). Perbandingan ini menilai konfigurasi secara menyeluruh, bukan *ablation study* yang mengisolasi pengaruh arsitektur.
- **Batas waktu observasi.** Evaluasi mengikuti skema *walk-forward*: riwayat deteksi hanya digunakan jika periode pengamatannya telah berakhir pada saat prakiraan dibuat. Data ET/PET sebelum 2021 yang dihasilkan melalui *gap filling* tidak digunakan sebagai prediktor.
- **Batasan.** Data 2026 merupakan *benchmark* retrospektif yang telah digunakan untuk membandingkan eksperimen. Hasilnya bukan bukti generalisasi ke musim baru atau kesiapan operasional. Warna peta menunjukkan skor risiko, bukan probabilitas yang telah dikalibrasi.

`notebooks/00_acquisition/`, `notebooks/01_initial-eda/`, `notebooks/02_preprocessing/`, dan `notebooks/03_eda-after/` menyimpan alur data. Jalankan kontrak data dan model dengan `.venv/bin/python -m unittest -v test_wildfire`.
