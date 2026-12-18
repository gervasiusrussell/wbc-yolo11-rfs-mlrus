"""Konfigurasi path dan seed untuk seluruh notebook dan skrip.

Semua path dibaca dari variabel lingkungan (lihat `.env.example`). Jika tidak
diisi, dipakai folder default di dalam repositori, sehingga proyek dapat
dijalankan di komputer mana pun tanpa mengubah kode.
"""

from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv bersifat opsional; tanpa paket ini hanya env sistem yang dibaca
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

REPO_ROOT = Path(__file__).resolve().parents[2]

if load_dotenv is not None:
    load_dotenv(REPO_ROOT / ".env")
elif (REPO_ROOT / ".env").is_file():  # pembaca .env sederhana bila python-dotenv tidak terpasang
    for _line in (REPO_ROOT / ".env").read_text(encoding="utf-8").splitlines():
        _key, _sep, _val = _line.partition("=")
        if _sep and not _key.strip().startswith("#"):
            os.environ.setdefault(_key.strip(), _val.strip().strip("\"'"))


def _path(env_name: str, default: Path) -> Path:
    """Ambil path dari env; path relatif dihitung dari akar repositori."""
    value = os.getenv(env_name)
    if not value:
        return default
    p = Path(value).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


# --- Folder data ---------------------------------------------------------
# Data mentah Raabin-WBC: satu subfolder per arsip (berisi images/ dan jsons/).
RAW_DIR = _path("WBC_RAW_DIR", REPO_ROOT / "data" / "raw")
# Hasil antara yang dibuat notebook 00 (subset untuk gambar EDA).
INTERIM_DIR = _path("WBC_INTERIM_DIR", REPO_ROOT / "data" / "interim")
# Dataset YOLO final (images/, labels/, data.yaml) hasil notebook 01.
DATASET_DIR = _path("WBC_DATASET_DIR", REPO_ROOT / "data" / "processed" / "wbc_yolov11")
# Folder unduhan arsip .zip Raabin-WBC (dipakai sel ekstraksi di notebook 00).
DOWNLOAD_DIR = _path("WBC_DOWNLOAD_DIR", Path.home() / "Downloads")

# --- Folder keluaran -----------------------------------------------------
# Hasil training Ultralytics: <RUNS_DIR>/<nama_run>/weights/best.pt, results.csv, dst.
RUNS_DIR = _path("WBC_RUNS_DIR", REPO_ROOT / "runs" / "detect" / "Eksperimen_WBC")
# Bobot final yang ikut disimpan di repositori (dipakai notebook evaluasi dan aplikasi).
MODELS_DIR = _path("WBC_MODELS_DIR", REPO_ROOT / "models")
# Gambar dan tabel hasil analisis.
OUTPUTS_ROOT = _path("WBC_OUTPUT_DIR", REPO_ROOT / "outputs")

# --- Seed yang dipakai pada eksperimen ----------------------------------
# Nilai ini dicatat dari notebook; mengubahnya tidak mengubah notebook secara otomatis.
SEEDS = {
    "split_group": 42,        # 01_preprocessing_dan_split: np.random.default_rng (pembagian grup Film ID)
    "rfs": 42,                # 02a_train_rfs_oversampling: random.Random(SEED), pembulatan stokastik jumlah salinan
    "mlrus": 0,               # 02b_train_mlrus_undersampling: random.Random(SEED), urutan antrean hapus
    "yolo_train": 0,          # Ultralytics default (seed=0, deterministic=True)
    "bootstrap": 42,          # 04_evaluasi_komparatif_test: paired bootstrap (np.random.default_rng)
    "visualisasi": 42,        # random.seed pada pengambilan sampel gambar di notebook EDA/plot
}

# Model bobot pra-latih awal (diunduh otomatis oleh Ultralytics bila belum ada).
PRETRAINED_WEIGHTS = "yolo11m.pt"

# Nama berkas bobot final di MODELS_DIR.
MODEL_FILES = {
    "baseline": "yolo11m_baseline_best.pt",
    "rfs_t0p25": "yolo11m_rfs_t0p25_best.pt",
    "mlrus_p25": "yolo11m_mlrus_p25_best.pt",
}
