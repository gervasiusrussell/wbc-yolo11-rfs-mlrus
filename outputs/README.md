# Outputs

Gambar dan tabel hasil analisis yang dibuat notebook.

| Folder | Dibuat oleh | Isi |
|---|---|---|
| `eda/` | notebook 01b, 02, 02a, 02b, 03 | audit pHash, confusion matrix per arm (split val), distribusi split, contoh prediksi benar/salah/low-confidence |
| `eval_test/` | notebook 04 | perbandingan tiga arm pada test set: `lapis1_map_summary.csv`, `lapis1_map_per_class.csv`, `lapis23_operational_counting.csv`, `compare_3arms_cm_test.png` |

Catatan penamaan: `eda/cm_5wbc_val.png` adalah baseline, `eda/cm_5wbc_val_RFS.png` adalah RFS, dan `eda/mlrus_25/cm_5wbc_val_RFS.png` adalah **ML-RUS** (nama berkas mengikuti kode notebook 02b, yang menyalin nama dari notebook RFS).

Folder ini dapat dibuat ulang dengan menjalankan notebook terkait. Lokasi diatur lewat `WBC_OUTPUT_DIR`.
