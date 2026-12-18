"""Uji signifikansi per kelompok kelas: kelas mayoritas vs kelas minoritas.

Satu pertanyaan: apakah selisih galat antar-skenario signifikan pada kelompok mayoritas
(Neutrophil + Lymphocyte) dan pada kelompok minoritas (Monocyte + Basophil + Eosinophil)?
Kelima kelas masuk. Tidak ada training ulang.

Untuk kelompok g dan citra i:
  galat_g(i) = jumlah FP + FN semua kelas dalam kelompok g   (pencocokan sama dengan uji_signifikansi.py)

Ujinya satu: Wilcoxon signed-rank berpasangan pada galat_g per citra untuk tiga pasangan
skenario. Karena ada 2 kelompok x 3 pasangan = 6 uji, p dikoreksi Holm; kolom `p` pada
keluaran adalah p yang sudah dikoreksi itu (p mentah tetap ada di CSV).

Keluaran: OUTPUTS_ROOT/eval_test/lapis5_per_kelompok.csv
Data per citra (TP/FP/FN per kelas) dibaca dari cache lapis4_per_kelas_vektor.npz; bila belum ada,
skrip melakukan inferensi sekali (beberapa menit) dan menyimpannya.

Jalankan dari akar repositori:
  python src/wbc/uji_signifikansi_kelompok.py
  python src/wbc/uji_signifikansi_kelompok.py --ulang     # abaikan cache, inferensi ulang
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wbc.config import DATASET_DIR, MODEL_FILES, MODELS_DIR, OUTPUTS_ROOT  # noqa: E402
from wbc.uji_signifikansi import ALPHA, ARMS, PAIRS, evaluate  # noqa: E402

KELOMPOK = {
    "Mayoritas (Neutrophil + Lymphocyte)": [0, 1],
    "Minoritas (Monocyte + Basophil + Eosinophil)": [2, 3, 4],
}


def galat_kelompok(res: dict, ids: list[int]) -> np.ndarray:
    return (res["fp"][:, ids] + res["fn"][:, ids]).sum(axis=1)


def holm(p: np.ndarray) -> np.ndarray:
    m, out, running = len(p), np.zeros(len(p)), 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, min(1.0, p[idx] * (m - rank)))
        out[idx] = running
    return out


def uji_kelompok(results: dict) -> pd.DataFrame:
    rows = []
    for nama, ids in KELOMPOK.items():
        for a, b in PAIRS:
            ea, eb = galat_kelompok(results[a], ids), galat_kelompok(results[b], ids)
            n_diff = int((ea != eb).sum())
            p = 1.0 if n_diff == 0 else float(wilcoxon(ea, eb, zero_method="wilcox").pvalue)
            rows.append({"kelompok": nama, "perbandingan": f"{a} vs {b}", "galat_1": ea.mean(),
                         "galat_2": eb.mean(), "n_berbeda": n_diff, "p_mentah": p})
    df = pd.DataFrame(rows)
    df["p"] = holm(df["p_mentah"].values)
    df["signifikan"] = np.where(df["p"] < ALPHA, "Ya", "Tidak")
    return df


def kumpulkan(ulang: bool) -> dict:
    cache = OUTPUTS_ROOT / "eval_test" / "lapis4_per_kelas_vektor.npz"
    if cache.is_file() and not ulang:
        z = np.load(cache)
        return {arm: {k: z[f"{arm}_{k}"] for k in ("tp", "fp", "fn")} for arm in ARMS}

    import torch
    device = 0 if torch.cuda.is_available() else "cpu"
    img_dir, lbl_dir = DATASET_DIR / "images" / "test", DATASET_DIR / "labels" / "test"
    img_paths = sorted(img_dir.glob("*.*"))
    if not img_paths:
        sys.exit(f"Citra test tidak ditemukan di {img_dir}. Atur WBC_DATASET_DIR (lihat .env.example).")
    results = {}
    for arm, key in ARMS.items():
        print(f"Inferensi {arm} pada {len(img_paths)} citra ...", flush=True)
        results[arm] = evaluate(MODELS_DIR / MODEL_FILES[key], img_paths, lbl_dir, device)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"{a}_{k}": v for a, r in results.items() for k, v in r.items()})
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ulang", action="store_true", help="abaikan cache dan lakukan inferensi ulang")
    args = ap.parse_args()

    df = uji_kelompok(kumpulkan(args.ulang))
    print(f"Wilcoxon signed-rank pada galat (FP + FN) per citra; p dikoreksi Holm untuk {len(df)} uji\n")
    print(df[["kelompok", "perbandingan", "galat_1", "galat_2", "n_berbeda", "p", "signifikan"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    out = OUTPUTS_ROOT / "eval_test" / "lapis5_per_kelompok.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    print(f"\nTersimpan di {out}")


if __name__ == "__main__":
    main()
