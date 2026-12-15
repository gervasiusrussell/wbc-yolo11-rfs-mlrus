# Data

Dataset tidak disertakan di repositori (ukuran puluhan GB dan berlisensi dari penyedia). Folder ini hanya berisi instruksi dan daftar split yang dipakai pada skripsi.

```
data/
├── raw/          # data mentah Raabin-WBC (diisi manual, di-ignore git)
├── interim/      # hasil antara notebook 00 (di-ignore git)
├── processed/    # dataset YOLO final hasil notebook 01 (di-ignore git)
└── splits/       # daftar berkas per split dan manifest sampling (ikut git)
```

## 1. Sumber data

**Raabin-WBC**: Kouzehkanan, Z. M., Saghari, S., Tavakoli, E., et al. (2021). *Raabin-WBC: a large free access dataset of white blood cells from normal peripheral blood*. bioRxiv.
Unduh dari <https://raabindata.com> (bagian citra *full microscope*: citra `.jpg` beserta anotasi `.json`). Periksa dan ikuti syarat penggunaan dataset pada situs tersebut sebelum memakai atau mendistribusikan ulang.

Skripsi memakai 28 arsip (27 preparat mikroskop pertama + 1 arsip mikroskop kedua), total **6.937 citra** dan 6.937 berkas JSON:

| Mikroskop | Arsip (Film ID) |
|---|---|
| Pertama (foto ponsel, orientasi portrait, perlu diputar 90° CCW) | `95-5-10-1`, `95-5-11-1`, `95-5-13-1`, `95-7-24-1`, `95-7-24-2`, `95-8-3-2`, `95-8-5-1`, `95-8-8-3`, `95-8-24-5`, `95-8-24-6`, `95-8-24-7`, `95-8-26-1`, `95-8-29-2`, `95-9-1-1`, `95-9-1-2`, `95-9-1-3`, `95-9-3-1`, `95-9-3-2`, `95-9-3-3`, `95-9-3-4`, `95-9-3-5`, `95-9-4-1`, `95-9-4-3`, `95-9-4-4`, `95-9-4-5`, `95-9-4-6`, `95-9-4-7` |
| Kedua (kelas Basophil; EXIF Orientation = 6) | `cml-baso1,3` (319 citra, 4 sesi pengambilan harian) |

## 2. Struktur yang diharapkan di `data/raw/`

Satu folder per arsip, berisi `images/` dan `jsons/` dengan nama berkas yang sama:

```
data/raw/
├── 95-5-10-1/
│   ├── images/20160731_120755.jpg
│   └── jsons/20160731_120755.json
├── ...
└── cml-baso1,3/
    ├── images/cml-baso1,3_20190526_163027.jpg
    └── jsons/cml-baso1,3_20190526_163027.json
```

Jika arsip masih berbentuk `.zip` di folder unduhan, sel terakhir notebook `00_eda_dan_label_mapping.ipynb` mengekstraknya ke `data/raw/` (lokasi unduhan diatur lewat `WBC_DOWNLOAD_DIR`).
Lokasi lain bisa dipakai dengan mengisi `WBC_RAW_DIR` di `.env`.

## 3. Membuat dataset YOLO

Jalankan `notebooks/01_preprocessing_dan_split.ipynb`. Hasilnya di `data/processed/wbc_yolov11/` (`images/{train,val,test}`, `labels/{train,val,test}`, `data.yaml`):

| Split | Citra | Grup (Film ID / sesi) |
|---|---:|---:|
| train | 4.538 | 22 |
| val | 709 | 5 |
| test | 662 | 3 |

8 kelas: `0 Neutrophil, 1 Lymphocyte, 2 Monocyte, 3 Basophil, 4 Eosinophil, 5 Artifact, 6 Unknown, 7 Others`. Evaluasi utama memakai 5 kelas WBC (ID 0-4); tiga kelas lain berfungsi sebagai kelas non-WBC agar model belajar menolak artefak.

## 4. Verifikasi dataset

Setelah notebook 01 selesai:

```bash
python src/wbc/verify_splits.py
```

Skrip membandingkan nama berkas dataset dengan `data/splits/{train,val,test}.txt` dan memeriksa tidak ada Film ID yang muncul di lebih dari satu split. Keluaran yang diharapkan: semua baris `[OK]` dan jumlah grup `{'train': 22, 'val': 5, 'test': 3}`.

## 5. Isi `data/splits/`

| Berkas | Isi |
|---|---|
| `train.txt`, `val.txt`, `test.txt` | nama citra per split (4.538 / 709 / 662 baris) |
| `train_rfs_t0p25_copies.csv` | jumlah salinan tiap citra train pada manifest RFS (t = 0,25; total 5.361 baris) |
| `train_mlrus_p25_kept.txt` | citra train yang dipertahankan ML-RUS (P = 25%; 3.404 citra) |

Manifest RFS dan ML-RUS dibangkitkan ulang oleh notebook `02a` dan `02b` (deterministik dengan seed pada `src/wbc/config.py`); berkas di sini dipakai untuk membandingkan hasil.
