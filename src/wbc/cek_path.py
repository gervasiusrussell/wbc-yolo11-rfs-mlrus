"""Periksa apakah semua path yang dipakai notebook dan skrip ada di komputer ini.

Jalankan dari akar repositori:  python src/wbc/cek_path.py
Jika ada baris GAGAL, isi/ubah file .env (contoh: .env.example), lalu jalankan lagi.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wbc.config import DATASET_DIR, MODEL_FILES, MODELS_DIR, OUTPUTS_ROOT, RAW_DIR, RUNS_DIR  # noqa: E402

gagal = 0


def cek(judul: str, ok: bool, path: Path | str, wajib: bool = True) -> None:
    global gagal
    status = "OK    " if ok else ("GAGAL " if wajib else "lewati")
    gagal += (not ok) and wajib
    print(f"[{status}] {judul}: {path}")


print("== Notebook 02, 02a, 02b, 03, 04: dataset final dan bobot ==")
cek("WBC_DATASET_DIR/data.yaml", (DATASET_DIR / "data.yaml").is_file(), DATASET_DIR / "data.yaml")
for split in ("train", "val", "test"):
    n_img = len(list((DATASET_DIR / "images" / split).glob("*.*")))
    n_lbl = len(list((DATASET_DIR / "labels" / split).glob("*.txt")))
    cek(f"citra {split} = {n_img}, label = {n_lbl}", n_img > 0 and n_img == n_lbl, DATASET_DIR / "images" / split)
for key, fname in MODEL_FILES.items():
    cek(f"bobot {key}", (MODELS_DIR / fname).is_file(), MODELS_DIR / fname)

print("\n== Notebook 02, 02a, 02b: folder hasil training (untuk sel evaluasi setelah training) ==")
for nama in ("yolov11_3_basic", "yolov11_3_basic-2", "yolov11_3_rfs_t0p25", "yolov11_3_mlrus_p25"):
    ada = (RUNS_DIR / nama / "weights" / "best.pt").is_file()
    cek(nama, ada, RUNS_DIR / nama / "weights" / "best.pt", wajib=nama != "yolov11_3_basic")

print("\n== Notebook 00, 01, 01b, 03: data mentah Raabin-WBC ==")
films = [d for d in RAW_DIR.iterdir() if d.is_dir()] if RAW_DIR.is_dir() else []
lengkap = [d for d in films if (d / "images").is_dir() and (d / "jsons").is_dir()]
cek(f"{len(lengkap)} dari {len(films)} folder punya images/ dan jsons/", bool(films) and len(lengkap) == len(films), RAW_DIR)

print("\n== Keluaran ==")
cek("OUTPUTS_ROOT (dibuat otomatis bila belum ada)", True, OUTPUTS_ROOT)

print("\nSEMUA PATH WAJIB OK" if not gagal else f"\n{gagal} path wajib GAGAL. Periksa file .env.")
sys.exit(1 if gagal else 0)
