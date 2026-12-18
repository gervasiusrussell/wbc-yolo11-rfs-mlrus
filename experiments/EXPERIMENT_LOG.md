# Log Eksperimen (Lampiran B)

Dibangkitkan otomatis oleh `src/wbc/export_experiment_log.py` dari `experiments/runs_metadata.yaml` dan arsip run di `experiments/runs/`. Tabel mentah: [`experiment_log.csv`](experiment_log.csv). Alasan pemilihan parameter P dan t: [`PARAMETER_SELECTION.md`](PARAMETER_SELECTION.md).

Mencakup tiga eksperimen penelitian: baseline, ML-RUS (undersampling), dan RFS (oversampling).

Run juga dapat dilihat di MLflow lewat `src/wbc/import_to_mlflow.py` (impor setelah training dari `results.csv` dan `args.yaml`, bukan logging saat training; cara pakai di README).

## 1. Ringkasan run

| ID | Status | Model | Sampling | Citra train | Epoch (terbaik/jalan) | Waktu training | Val mAP50-95 | Seed |
|---|---|---|---|---|---|---|---|---|
| Exp A | final | yolo11m.pt | tidak ada | 4538 | 75/95 | 6 j 38 m | 0.7426 | 0 |
| Exp B | final | yolo11m.pt | ML-RUS | 3404 | 57/77 | 4 j 04 m | 0.7212 | 0 |
| Exp C | final | yolo11m.pt | RFS | 4538 citra unik (5.361 baris manifest) | 64/84 | 6 j 29 m | 0.7442 | 0 |

Metrik val diambil pada epoch terbaik (kriteria Ultralytics 8.4.220: mAP50-95 tertinggi) untuk 8 kelas (5 WBC + Artifact, Unknown, Others).

## 2. Hasil test set (662 citra, notebook 04)

| ID | mAP50 (8 kelas) | mAP50-95 (8 kelas) | Macro mAP50-95 (5 WBC) | Minority mAP50-95 | Macro F1 (5 WBC) | Minority F1 | Total FP | Mean MAE (5 kelas) |
|---|---|---|---|---|---|---|---|---|
| Exp A | 0.833 | 0.782 | 0.9146 | 0.8677 | 0.9023 | 0.8578 | 50 | 0.0154 |
| Exp B | 0.828 | 0.769 | 0.9086 | 0.8596 | 0.8805 | 0.8223 | 62 | 0.0190 |
| Exp C | 0.824 | 0.777 | 0.9248 | 0.8847 | 0.9161 | 0.8764 | 43 | 0.0127 |

Conf=0,25, IoU pencocokan=0,5, NMS IoU=0,5 (dikunci, tanpa tuning pada test). Minority = Monocyte, Basophil, Eosinophil. Detail per kelas: `outputs/eval_test/`.

## 3. Uji signifikansi (test set, n = 662 citra)

Dihitung oleh `src/wbc/uji_signifikansi.py`.

Wilcoxon signed-rank berpasangan pada galat per citra (FP + FN), dikoreksi Holm-Bonferroni (3 perbandingan), alpha = 0,05.

| Perbandingan | Rata-rata galat 1 | Rata-rata galat 2 | Citra yang berbeda | p mentah | p Holm | Signifikan |
|---|---|---|---|---|---|---|
| Baseline vs ML-RUS | 0.0921 | 0.1103 | 32 | 0.2052 | 0.2357 | Tidak |
| Baseline vs RFS | 0.0921 | 0.0755 | 25 | 0.1178 | 0.2357 | Tidak |
| ML-RUS vs RFS | 0.1103 | 0.0755 | 36 | 0.0153 | 0.0459 | Ya |

Paired bootstrap (1000 resampel, seed 42) untuk selisih Macro F1 5 WBC. Signifikan bila CI 95% tidak memuat 0.

| Selisih | Rata-rata | CI 95% | Signifikan |
|---|---|---|---|
| ML-RUS - Baseline | -0.0214 | [-0.0478, +0.0040] | Tidak |
| RFS - Baseline | +0.0140 | [-0.0098, +0.0378] | Tidak |
| RFS - ML-RUS | +0.0354 | [+0.0073, +0.0645] | Ya |

**Kesimpulan:** baik ML-RUS maupun RFS **tidak berbeda signifikan dari baseline**. Satu-satunya perbedaan signifikan adalah RFS lebih baik daripada ML-RUS.

Keterbatasan: satu seed training per skenario; citra dari preparat yang sama diperlakukan independen; mAP tidak diuji; tidak signifikan berarti belum terbukti ada beda, bukan terbukti sama.

## 4. Lingkungan dan seed

| Komponen | Nilai |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB (driver 621.47) |
| CPU | AMD Ryzen 5 5600H (6 core / 12 thread) |
| RAM | 15,3 GB |
| catatan | GPU tercatat di output notebook; CPU dan RAM dibaca dari laptop penulis (GPU identik). |
| OS | Windows 11 Home Single Language |
| python | 3.10.19 |
| ultralytics | 8.4.220 |
| torch | 2.7.1+cu118 |
| cuda | 11.8 |
| opencv | 4.10.0 (opencv-python-headless 4.10.0.84) |

| Seed | Nilai |
|---|---|
| pembagian_grup_numpy | 42 |
| rfs | 42 |
| mlrus | 0 |
| training_ultralytics | 0 (default, deterministic=True) |
| bootstrap | 42 |
| visualisasi | 42 |

## 5. Detail run

### Exp A · `yolov11_3_basic-2` (final)

- **Tujuan:** Kontrol: YOLO11m tanpa teknik penanganan imbalance.
- **Model:** yolo11m.pt (YOLO11m, 20,0 jt parameter, 67,8 GFLOPs)
- **Dataset:** wbc_yolov11_3_basic (split berbasis grup Film ID); citra train: 4538
- **Sampling:** tidak ada (-)
- **Hyperparameter:** epochs=100, patience=20, batch=8, imgsz=640, optimizer=AdamW (lr0=0,000833, dipilih otomatis oleh optimizer=auto), seed=0, deterministic=True; augmentasi bawaan Ultralytics (mosaic=1.0, fliplr=0.5, hsv_h/s/v=0.015/0.7/0.4, scale=0.5, translate=0.1). Daftar lengkap: `runs/expA_baseline/args.yaml`
- **Epoch:** 95 dari 100 (early stopping: ya), terbaik di epoch 75
- **Waktu training:** 6 j 38 m (14499+9438 detik)
- **Val (epoch terbaik):** P=0.7598, R=0.7081, mAP50=0.7794, mAP50-95=0.7426
- **Test:** mAP50=0.833, mAP50-95=0.782 (8 kelas); Macro F1 5 WBC=0.9023; MAE rata-rata=0.0154
- **Notebook:** `notebooks/02_train_baseline.ipynb`
- **Catatan:** Training terputus pada epoch 58 lalu dilanjutkan dengan resume=True dari last.pt (mulai epoch 59 sampai early stopping di epoch 95). Kolom waktu pada results.csv direset saat resume, sehingga waktu total dihitung sebagai jumlah dua segmen. Bagian epoch 59 yang terputus tidak tercatat.
- **Artefak:** [`runs/expA_baseline/`](runs/expA_baseline/) (args.yaml, results.csv, kurva, confusion matrix)

### Exp B · `yolov11_3_mlrus_p25` (final)

- **Tujuan:** Undersampling ML-RUS (Charte et al., 2015) pada split train.
- **Model:** yolo11m.pt
- **Dataset:** wbc_yolov11_3_basic + manifest train_mlrus_p25.txt; citra train: 3404
- **Sampling:** ML-RUS (P = 25% (1.134 citra dihapus, 53 near-duplicate pHash d<=10 dihapus lebih dulu), MeanIR = 7,71, minority bag 845 citra, seed 0)
- **Hyperparameter:** epochs=100, patience=20, batch=8, imgsz=640, optimizer=AdamW (lr0=0,000833), seed=0, deterministic=True; augmentasi bawaan Ultralytics (mosaic=1.0, fliplr=0.5, hsv_h/s/v=0.015/0.7/0.4, scale=0.5, translate=0.1). Daftar lengkap: `runs/expB_mlrus_p25/args.yaml`
- **Epoch:** 77 dari 100 (early stopping: ya), terbaik di epoch 57
- **Waktu training:** 4 j 04 m (14691 detik)
- **Val (epoch terbaik):** P=0.6941, R=0.7423, mAP50=0.7663, mAP50-95=0.7212
- **Test:** mAP50=0.828, mAP50-95=0.769 (8 kelas); Macro F1 5 WBC=0.8805; MAE rata-rata=0.0190
- **Notebook:** `notebooks/02b_train_mlrus_undersampling.ipynb`
- **Catatan:** Early stopping pada epoch 77.
- **Artefak:** [`runs/expB_mlrus_p25/`](runs/expB_mlrus_p25/) (args.yaml, results.csv, kurva, confusion matrix)

### Exp C · `yolov11_3_rfs_t0p25` (final)

- **Tujuan:** Oversampling RFS (Gupta et al., 2019) pada split train.
- **Model:** yolo11m.pt
- **Dataset:** wbc_yolov11_3_basic + manifest train_rfs_t0p25.txt; citra train: 4538 citra unik (5.361 baris manifest)
- **Sampling:** RFS (t = 0,25; hanya 5 kelas WBC yang di-oversample (Artifact/Unknown/Others dikunci 1x); seed 42)
- **Hyperparameter:** epochs=100, patience=20, batch=8, imgsz=640, optimizer=AdamW (lr0=0,000833), seed=0, deterministic=True; augmentasi bawaan Ultralytics (mosaic=1.0, fliplr=0.5, hsv_h/s/v=0.015/0.7/0.4, scale=0.5, translate=0.1). Daftar lengkap: `runs/expC_rfs_t0p25/args.yaml`
- **Epoch:** 84 dari 100 (early stopping: ya), terbaik di epoch 64
- **Waktu training:** 6 j 29 m (23384 detik)
- **Val (epoch terbaik):** P=0.6866, R=0.7867, mAP50=0.7801, mAP50-95=0.7442
- **Test:** mAP50=0.824, mAP50-95=0.777 (8 kelas); Macro F1 5 WBC=0.9161; MAE rata-rata=0.0127
- **Notebook:** `notebooks/02a_train_rfs_oversampling.ipynb`
- **Catatan:** Early stopping pada epoch 84. Bobot ini juga dipakai aplikasi Streamlit (src/app).
- **Artefak:** [`runs/expC_rfs_t0p25/`](runs/expC_rfs_t0p25/) (args.yaml, results.csv, kurva, confusion matrix)

## 6. Eksperimen dan audit data

| ID | Eksperimen | Notebook | Hasil | Status |
|---|---|---|---|---|
| D1 | Eksplorasi label mentah dan pemetaan kelas | `00_eda_dan_label_mapping` | 14 label asli Raabin-WBC dipetakan ke 8 kelas (Small/Large Lymph -> Lymphocyte; Unknn -> Unknown; Burst/Band/Not centered/Meta/NRBC -> Others). | dipakai |
| D2 | Audit kesepakatan antar-anotator | `01_preprocessing_dan_split` | Agree 7.471, single annotator 1.599, both null 1.132, hard conflict 367 sel (318 citra). Agreement 95,32%, Cohen's kappa 0,9369. Hard conflict menyentuh Eosinophil 11 sel dan Monocyte 48 sel. | dipakai |
| D3 | Audit orientasi EXIF citra cml-baso | `01_preprocessing_dan_split` | 319 citra, semua EXIF Orientation = 6 (4160x3120 mentah, 3120x4160 setelah EXIF). Box di luar batas: 24 citra jika EXIF diabaikan, 0 jika EXIF diterapkan. Solusi: EXIF dibakar ke piksel saat ekspor. | dipakai |
| D4 | Pembersihan label dan pembentukan grup | `01_preprocessing_dan_split` | 6.937 citra mentah -> 5.909 citra bersih (8.805 sel). Dibuang: hard_conflict 318, both_null 657, empty_cells 53. 30 grup (26 preparat normal + 4 sesi harian cml-baso). | dipakai |
| D5 | Optimasi split berbasis grup | `01_preprocessing_dan_split` | Random restart 500x + local search, seed 42, loss akhir 0,027446. Grup train/val/test = 22/5/3; citra 4.538/709/662; irisan grup antar split = 0. | dipakai |
| D6 | Undersampling train per gambar (Cell 2A) | `01_preprocessing_dan_split` | Train 4.538 -> 1.683 citra pada percobaan awal. Tidak diterapkan pada dataset final. | ditinggalkan |
| D7 | Audit redundansi visual pHash | `01b_audit_phash_near_duplicate` | 6.937 citra, 31 grup. Median jarak Hamming terdekat 18. d<=6: 128 citra (1,85%); d<=10: 144 (2,08%). Korelasi Spearman jarak waktu vs Hamming r = 0,0088. Film paling redundan: 95-5-10-1 (978 citra, 10,4% d<=10). | dipakai |
| D8 | Survei nilai t untuk RFS | `02a_train_rfs_oversampling` | t dicoba {0,001; 0,05; 0,10; 0,20; 0,25; 0,30; 0,40}. Dipilih t = 0,25 (Monocyte 2,02x, Basophil 2,50x, Eosinophil 2,72x; rasio Neutrophil:Eosinophil 19,5x -> 7,6x; baris manifest 5.361 = 1,18x). Alasan lengkap: PARAMETER_SELECTION.md. | dipakai |
| D9 | Penentuan kelas minoritas dan kuota ML-RUS | `02b_train_mlrus_undersampling` | MeanIR 7,71. Minoritas (dilindungi): Monocyte, Unknown, Basophil, Eosinophil (845 citra = 18,6%). P = 25% menghapus 1.134 citra -> 3.404 sisa; rasio Neutrophil:Eosinophil 19,5x -> 13,8x. Near-duplicate (pHash d<=10) di pool hapus: 53, seluruhnya terhapus. | dipakai |
| D10 | Sweep nilai P ML-RUS | `02b_train_mlrus_undersampling` | P = 48% menyamai rasio Neutrophil:Eosinophil 9,2x milik RFS t=0,2 (sisa 2.360 citra). Tidak dipakai; sel kode tidak bisa dijalankan ulang karena variabelnya berasal dari revisi sebelumnya. | ditinggalkan |

## 7. Cara memperbarui

1. Tambahkan folder run baru di `experiments/runs/<nama>/` (salin `args.yaml`, `results.csv`, gambar kurva).
2. Tambahkan entri pada `experiments/runs_metadata.yaml`.
3. Jalankan `python src/wbc/export_experiment_log.py`.
