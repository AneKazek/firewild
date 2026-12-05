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

## Studi ablasi pada checkpoint

```bash
.venv/bin/python -u patch_fire_ablation.py --checkpoint artifacts/models/patch_fire_sweep_encoder/model.pt
```

Studi ini menonaktifkan jalur arsitektur, kelompok fitur, atau komponen koreksi skor saat inferensi. Bobot, normalisasi, data uji, dan ambang validasi tetap sama. Hasil menunjukkan ketergantungan *checkpoint* terhadap komponen tersebut, bukan pengaruhnya jika model dilatih ulang. Penghilangan fitur turunan tidak sama dengan simulasi gangguan sensor fisik karena informasi dari sensor yang sama dapat tetap muncul pada fitur lain.

Keluaran berada di `artifacts/reports/patch_fire_sweep_encoder_ablation/`: `metrics.csv` dan `summary.json` berisi metrik serta selisih terhadap *checkpoint* utuh, `windows.csv` berisi hasil per periode, dan `slices.csv` membedakan *patch* yang memiliki deteksi sebelumnya, yang tidak memiliki deteksi, dan yang tidak memiliki observasi sebelumnya. Interval persentil 95% untuk selisih AP dan F1 menggunakan *paired moving-block bootstrap* tiga periode; interval ini bersifat eksploratif karena hanya mencakup satu tahun uji.

### Hasil pada data uji 2026

Sebanyak 35 varian dibandingkan dengan *checkpoint* utuh pada 11.440 pasangan *patch*–periode, menggunakan ambang validasi 0,3116. Tabel berikut merangkum hasil utama.

| Varian | AP | F1 | Δ F1 |
| --- | ---: | ---: | ---: |
| **Checkpoint utuh** | **0,8017** | **0,7440** | — |
| Tanpa cabang temporal | 0,7859 | 0,7315 | −0,0125 |
| Tanpa *self-attention* | 0,7925 | 0,7342 | −0,0098 |
| Tanpa *query* per *patch* | 0,7943 | 0,7341 | −0,0099 |
| Tanpa *feed-forward layer* temporal | 0,8013 | 0,7423 | −0,0017 |
| Tanpa *positional embedding* | 0,8019 | 0,7431 | −0,0009 |
| Tanpa kedua jalur CNN spasial | 0,7695 | 0,7038 | −0,0402 |
| Tanpa fitur paparan api periode terakhir | 0,7321 | 0,6398 | −0,1042 |
| Tanpa indikator ketersediaan data | 0,7531 | 0,5612 | −0,1828 |
| Tanpa penyesuaian skor berdasarkan aktivitas kebakaran | 0,7954 | 0,6854 | −0,0586 |
| Tanpa koreksi bobot kelas saat inferensi | 0,8017 | 0,6743 | −0,0697 |

- **Cabang temporal** meningkatkan AP sebesar 1,58 poin persentase dan F1 sebesar 1,25 poin persentase dibandingkan varian tanpa cabang tersebut. Pada ambang yang sama, model utuh menghasilkan 99 alarm palsu lebih sedikit, tetapi melewatkan 21 kasus positif lebih banyak.
- **Koreksi bobot kelas** menggeser skor tanpa mengubah urutannya. Karena itu, AP tetap sama, sedangkan F1 berubah pada ambang tetap.
- **Riwayat deteksi** membedakan tingkat kesulitan. F1 model utuh mencapai 0,8566 pada *patch* dengan deteksi sebelumnya, tetapi hanya 0,5018 pada *patch* dengan observasi sebelumnya tanpa deteksi kebakaran.

## Protokol evaluasi

- **Target.** Label positif menunjukkan setidaknya satu deteksi kebakaran dalam sebuah *patch* pada interval `[input_end, input_end + 16 hari)`. *Patch* tanpa deteksi diberi label negatif hanya jika label piksel diketahui pada sedikitnya 80% area *patch* yang berada di dalam wilayah studi. Label yang tidak diketahui tidak disertakan dalam evaluasi.
- **Metrik.** Data uji mencakup 19 periode pada 2026 dengan 11.440 pasangan *patch* dan periode berlabel, termasuk 1.728 pasangan positif. *Average precision* (AP) merupakan metrik utama. F1, *precision*, *recall*, dan jumlah alarm palsu dihitung pada ambang yang ditetapkan menggunakan data validasi.
- **Pembagian data.** Keempat *baseline* menggunakan data latih 2021–2024 dan data validasi 2025. Patch Fire Sweep Encoder menggunakan arsip yang lebih panjang, normalisasi pada setiap *fold*, dan kalibrasi berdasarkan empat musim validasi maju (2019, 2023, 2024, dan 2025). Perbandingan ini menilai konfigurasi secara menyeluruh, bukan *ablation study* yang mengisolasi pengaruh arsitektur.
- **Batas waktu observasi.** Evaluasi mengikuti skema *walk-forward*: riwayat deteksi hanya digunakan jika periode pengamatannya telah berakhir pada saat prakiraan dibuat. Data ET/PET sebelum 2021 yang dihasilkan melalui *gap filling* tidak digunakan sebagai prediktor.
- **Batasan.** Data 2026 merupakan *benchmark* retrospektif yang telah digunakan untuk membandingkan eksperimen. Hasilnya bukan bukti generalisasi ke musim baru atau kesiapan operasional. Warna peta menunjukkan skor risiko, bukan probabilitas yang telah dikalibrasi.

`notebooks/00_acquisition/`, `notebooks/01_initial-eda/`, `notebooks/02_preprocessing/`, dan `notebooks/03_eda-after/` menyimpan alur data. Jalankan kontrak data dan model dengan `.venv/bin/python -m unittest -v test_wildfire`.
