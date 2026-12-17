# Perbandingan RFS dan ML-RUS pada YOLO11 untuk Deteksi dan Klasifikasi Sel Darah Putih dalam Citra Utuh Apusan Darah Tepi

Repositori kode, hasil, dan log eksperimen untuk skripsi Program Data Science, School of Computer Science, Universitas Bina Nusantara (2026).

**Penulis:** Hans Ardianta, Jonathan William Gunawan, Gervasius Russell
**Pembimbing:** Karli Eka Setiawan, S.Si., M.Kom.

*Comparison of RFS and ML-RUS in YOLO11 for White Blood Cell Detection and Classification in Uncropped Peripheral Blood Smears.*

## Ringkasan

Hitung jenis leukosit pada apusan darah tepi masih banyak dikerjakan manual dan memakan waktu. Penelitian ini mendeteksi, mengklasifikasi, dan menghitung lima jenis sel darah putih (Neutrophil, Lymphocyte, Monocyte, Basophil, Eosinophil) pada **citra utuh** (bukan sel yang sudah dipotong) dengan YOLO11m, dan membandingkan dua cara menangani ketimpangan kelas terhadap baseline:

| Skenario | Teknik | Parameter |
|---|---|---|
| Exp A | Baseline | tanpa sampling |
| Exp B | ML-RUS (Multi-Label Random Undersampling) | P = 25% |
| Exp C | RFS (Repeat Factor Sampling) | t = 0,25 |

Data: [Raabin-WBC](https://raabindata.com), 5.909 citra bersih (8.805 sel), dibagi per preparat (Film ID) menjadi 4.538 / 709 / 662 citra train / val / test tanpa kebocoran antar split. Alasan pemilihan P dan t: [`experiments/PARAMETER_SELECTION.md`](experiments/PARAMETER_SELECTION.md).

## Hasil utama (test set, 662 citra)

| | Exp A baseline | Exp B ML-RUS | Exp C RFS |
|---|---:|---:|---:|
| Macro mAP@50-95 (5 WBC) | 0,9146 | 0,9086 | **0,9248** |
| Minority mAP@50-95 (Mono, Baso, Eos) | 0,8677 | 0,8596 | **0,8847** |
| Macro F1 (5 WBC, conf 0,25) | 0,9023 | 0,8805 | **0,9161** |
| Minority F1 | 0,8578 | 0,8223 | **0,8764** |
| Total false positive | 50 | 62 | **43** |
| MAE jumlah sel per kelas (rata-rata) | 0,0154 | 0,0190 | **0,0127** |

Uji berpasangan (Wilcoxon + Holm-Bonferroni pada galat FP+FN per citra, dan paired bootstrap 95% CI pada selisih Macro-F1): hanya perbedaan **RFS vs ML-RUS** yang signifikan (p Holm = 0,0459; ΔMacro-F1 = 0,035, CI [0,007; 0,065]). Perbedaan RFS vs baseline dan ML-RUS vs baseline tidak signifikan (CI memuat 0). Rincian: [`experiments/EXPERIMENT_LOG.md`](experiments/EXPERIMENT_LOG.md) dan `outputs/eval_test/`.

## Struktur repositori

```
.
├── README.md
├── requirements.txt            # versi dikunci (lingkungan training)
├── environment.yml             # alternatif conda
├── .env.example                # variabel lingkungan (path); tidak ada credential
├── data/                       # instruksi data + daftar split (data mentah tidak disertakan)
│   ├── README.md
│   └── splits/                 # train/val/test, manifest RFS dan ML-RUS
├── notebooks/                  # pipeline, urut sesuai penomoran
├── src/
│   ├── wbc/                    # config path/seed, verifikasi split, ekspor log eksperimen
│   └── app/                    # aplikasi demo Streamlit
├── models/                     # bobot final (3 × best.pt)
├── outputs/                    # gambar dan tabel hasil
└── experiments/                # Lampiran B: log eksperimen, arsip run, alasan parameter
```

## Instalasi

Prasyarat: Python 3.10, Git, dan (disarankan) GPU NVIDIA dengan CUDA 11.8. Training asli memakai RTX 3060 Laptop 6 GB.

```bash
# 1. Ambil kode
git clone https://github.com/gervasiusrussell/wbc-yolo11-rfs-mlrus.git
cd wbc-yolo11-rfs-mlrus

# 2. Buat lingkungan (pilih salah satu)
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
#   atau: conda env create -f environment.yml && conda activate wbc-yolo11

# 3. Atur path (opsional; default sudah di dalam repositori)
cp .env.example .env                 # Windows: copy .env.example .env

# 4. Daftarkan kernel Jupyter dan buka notebook
python -m ipykernel install --user --name wbc-yolo11
jupyter lab
```

Tanpa GPU NVIDIA, ikuti petunjuk di baris atas `requirements.txt` (PyTorch versi CPU). Evaluasi tetap bisa dijalankan; training akan sangat lambat.

## Data

Dataset tidak disertakan. Ikuti [`data/README.md`](data/README.md) untuk mengunduh Raabin-WBC, menaruhnya di `data/raw/`, dan memverifikasi hasil preprocessing dengan:

```bash
python src/wbc/verify_splits.py
```

## Menjalankan pipeline

Jalankan notebook di `notebooks/` berurutan:

| Notebook | Isi | Waktu training tercatat* |
|---|---|---|
| `00_eda_dan_label_mapping` | EDA label mentah, pemetaan 14 → 8 kelas | - |
| `01_preprocessing_dan_split` | audit anotator/EXIF, pembersihan, split per grup, ekspor YOLO | - |
| `01b_audit_phash_near_duplicate` | audit redundansi visual (dasar ambang near-duplicate) | - |
| `02_train_baseline` | training Exp A | ±6,6 jam |
| `02a_train_rfs_oversampling` | manifest RFS dan training Exp C | ±6,5 jam |
| `02b_train_mlrus_undersampling` | manifest ML-RUS dan training Exp B | ±4,1 jam |
| `03_plot_dan_analisis_data` | gambar EDA dan contoh prediksi | - |
| `04_evaluasi_komparatif_test` | evaluasi 3 arm pada test set + uji statistik | - |

\* Pada RTX 3060 Laptop (lihat log eksperimen). Waktu notebook non-training tidak diukur.

**Hanya ingin mereproduksi evaluasi?** Siapkan dataset (notebook 01) dan jalankan `04_evaluasi_komparatif_test.ipynb`; bobot sudah ada di `models/` sehingga training tidak perlu diulang.

## Reprodusibilitas

| Hal | Nilai |
|---|---|
| Seed pembagian grup | 42 (`np.random.default_rng`) |
| Seed RFS / ML-RUS | 42 / 0 |
| Seed training | 0 (default Ultralytics), `deterministic=True` |
| Seed bootstrap | 42 |
| Lingkungan | Python 3.10.19, Ultralytics 8.4.220, PyTorch 2.7.1+cu118, CUDA 11.8 |
| Perangkat keras | RTX 3060 Laptop 6 GB, Ryzen 5 5600H, 15,3 GB RAM, Windows 11 |

Semua seed tercatat di `src/wbc/config.py` dan `experiments/EXPERIMENT_LOG.md`. Catatan:

- Output teks pada notebook berasal dari run asli. Path pada kode diganti dengan konfigurasi `src/wbc/config.py`; logika kode tidak diubah.
- Hasil training GPU dapat berbeda tipis antar mesin, driver, atau versi library meskipun seed sama. Evaluasi (inferensi) dengan bobot di `models/` dan split di `data/splits/` seharusnya menghasilkan angka yang sama dengan yang dilaporkan.
- Beberapa sel pada notebook berisi percobaan lama; sel yang tidak boleh dijalankan ulang telah diubah menjadi dokumentasi (undersampling train pada notebook 01, resume training pada 02, sweep nilai P pada 02b).
- Pada mesin penulis folder run baseline bernama `yolov11_3_basic-2`; run baru memakai `yolov11_3_basic` (arsip asli di `experiments/runs/expA_baseline/`).

## Log eksperimen (Lampiran B)

[`experiments/EXPERIMENT_LOG.md`](experiments/EXPERIMENT_LOG.md) mencatat setiap run (model, hyperparameter, metrik, waktu training, seed), audit data, dan uji signifikansi untuk ketiga eksperimen. Tabel mentahnya di `experiments/experiment_log.csv`; arsip tiap run (args, kurva, confusion matrix) di `experiments/runs/`. Untuk membangkitkan ulang:

```bash
python src/wbc/export_experiment_log.py
```

### Uji signifikansi

```bash
python src/wbc/uji_signifikansi.py        # inferensi 3 bobot pada test set + Wilcoxon/Holm dan bootstrap
python src/wbc/export_experiment_log.py   # masukkan hasilnya ke EXPERIMENT_LOG.md
```

Perlu dataset hasil notebook 01 (`WBC_DATASET_DIR`). Tidak ada training. Hasil ditulis ke `outputs/eval_test/lapis4_*.csv`.

### Tampilan MLflow

Training dijalankan tanpa tool tracking. Run di MLflow adalah **impor setelah training** dari `results.csv`, `args.yaml`, dan CSV evaluasi; tidak ada training ulang dan tidak ada angka baru. Disarankan memakai virtual environment terpisah.

```bash
pip install -r requirements-tracking.txt
python src/wbc/import_to_mlflow.py                     # cukup sekali
mlflow ui --backend-store-uri sqlite:///mlflow.db      # buka http://127.0.0.1:5000
```

Di UI, pilih experiment `wbc-yolo11-rfs-mlrus`, centang ketiga run, lalu **Compare**. Di Windows, jika muncul galat encoding, jalankan `set PYTHONUTF8=1` lebih dulu.

## Aplikasi demo

```bash
pip install -r src/app/requirements.txt
streamlit run src/app/streamlit_app.py
```

Lihat [`src/app/README.md`](src/app/README.md).

## Rujukan utama

- Kouzehkanan, Z. M. et al. (2021). *Raabin-WBC: a large free access dataset of white blood cells from normal peripheral blood.* bioRxiv.
- Gupta, A., Dollár, P., & Girshick, R. (2019). *LVIS: A Dataset for Large Vocabulary Instance Segmentation.* CVPR. (Repeat Factor Sampling)
- Charte, F., Rivera, A. J., del Jesus, M. J., & Herrera, F. (2015). *Addressing imbalance in multilabel classification: Measures and random resampling algorithms.* Neurocomputing, 163, 3–16. (ML-RUS)
- Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11.* <https://docs.ultralytics.com/models/yolo11/>

## Lisensi

Lisensi kode belum ditetapkan. Data Raabin-WBC mengikuti ketentuan penyedianya. Ultralytics YOLO dan bobot turunannya berlisensi AGPL-3.0.
