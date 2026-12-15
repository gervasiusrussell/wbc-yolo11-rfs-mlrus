# Models

Bobot final (`best.pt`, dipilih dari epoch dengan fitness Ultralytics tertinggi pada split val). Semuanya YOLO11m (20,0 juta parameter, 67,8 GFLOPs) hasil fine-tuning dari `yolo11m.pt` pada 8 kelas.

| Berkas | Eksperimen | Run | Epoch terbaik | MD5 |
|---|---|---|---:|---|
| `yolo11m_baseline_best.pt` | Exp A: baseline | `yolov11_3_basic-2` | 75 | `e8fad9e5676965bbb67a37e217cb063d` |
| `yolo11m_mlrus_p25_best.pt` | Exp B: ML-RUS P = 25% | `yolov11_3_mlrus_p25` | 57 | `eb544bc85d7926a5ecf1ca47b7c17de9` |
| `yolo11m_rfs_t0p25_best.pt` | Exp C: RFS t = 0,25 | `yolov11_3_rfs_t0p25` | 64 | `fcd07ee61052c7ef2cdc3303f116e6e4` |

Periksa integritas:

```bash
md5sum models/*.pt        # Linux/macOS/Git Bash
Get-FileHash models\*.pt -Algorithm MD5   # PowerShell
```

Bobot ini dipakai oleh `notebooks/03_plot_dan_analisis_data.ipynb`, `notebooks/04_evaluasi_komparatif_test.ipynb`, dan (RFS) aplikasi di `src/app/`. Untuk melatih ulang dari awal, lihat `notebooks/02*_train_*.ipynb`; bobot pra-latih `yolo11m.pt` diunduh otomatis oleh Ultralytics.

Catatan lisensi: Ultralytics YOLO berlisensi AGPL-3.0; bobot turunan mengikuti ketentuan tersebut.
