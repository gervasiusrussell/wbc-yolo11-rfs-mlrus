"""Analisis deskriptif evaluasi pengguna (kuesioner Google Form, 7 pernyataan skala Likert 1-5).

Masukan : data/kuesioner/respons_anonim.csv (kode responden, tanpa nama, inisial, institusi, atau waktu isi)
Keluaran: outputs/user_eval/
  kuesioner_per_butir.csv   rata-rata, simpangan baku, median, dan persentase tiap pernyataan (semua, per kelompok, per cara uji coba)
  kuesioner_ringkasan.csv   skor rata-rata per responden: semua, per kelompok, per cara uji coba, beserta Cronbach alpha
  kuesioner_profil.csv      sebaran profil responden
  kuesioner_tema.csv        jumlah responden per tema pada jawaban terbuka (pengodean manual oleh penulis)
  likert_distribusi.png     sebaran skor 1-5 tiap pernyataan

Jalankan dari akar repositori:  python src/wbc/analisis_kuesioner.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data" / "kuesioner" / "respons_anonim.csv"
OUT = REPO_ROOT / "outputs" / "user_eval"
ITEMS = [f"p{i}" for i in range(1, 8)]

PERNYATAAN = {
    "p1": "Alur penggunaan aplikasi mudah dipahami dan dioperasikan",
    "p2": "Visualisasi hasil deteksi dan tabel rekapitulasi jelas dan mudah dibaca",
    "p3": "Pengaturan confidence threshold dan penghitungan sel berfungsi dengan baik",
    "p4": "Riwayat Pemrosesan dan tombol Reset memudahkan peninjauan ulang",
    "p5": "Waktu tunggu pemrosesan cukup cepat dan responsif",
    "p6": "Aplikasi berpotensi membantu meringankan hitung diferensial sebagai alat bantu awal",
    "p7": "Secara keseluruhan puas dan menilai layak dikembangkan lebih lanjut",
}
TEMA = {
    "UI": "Tampilan dan pengalaman pengguna (desain, warna, ukuran huruf, visualisasi)",
    "GEN": "Citra di luar data penelitian: resolusi, perbesaran, atau dataset lain",
    "INT": "Interpretasi hasil: nilai rujukan dan penjelasan untuk pembelajaran",
    "FITUR": "Fitur tambahan (sumber rujukan, laporan cetak, tampilan jumlah sel)",
    "DISC": "Penegasan bahwa aplikasi bukan alat diagnosis",
    "KINERJA": "Penayangan situs dan latensi",
    "SCOPE": "Perluasan ke bidang lain (patologi anatomi, histologi)",
}


def kategori(mean: float) -> str:
    """Interval rata-rata pada skala 1-5 (lebar 0,8)."""
    for batas, nama in [(1.80, "sangat tidak baik"), (2.60, "tidak baik"), (3.40, "cukup"), (4.20, "baik")]:
        if mean <= batas:
            return nama
    return "sangat baik"


def cronbach_alpha(x: pd.DataFrame) -> float:
    k = x.shape[1]
    return float(k / (k - 1) * (1 - x.var(ddof=1).sum() / x.sum(axis=1).var(ddof=1)))


def ringkas(df: pd.DataFrame, label: str, grup: str) -> list[dict]:
    rows = []
    for it in ITEMS:
        s = df[it]
        rows.append({"grup": grup, "label": label, "butir": it, "n": len(s), "rata_rata": round(s.mean(), 2),
                     "sd": round(s.std(ddof=1), 2), "median": float(s.median()),
                     "setuju_pct": round(100 * (s >= 4).mean(), 1), "netral_pct": round(100 * (s == 3).mean(), 1),
                     "tidak_setuju_pct": round(100 * (s <= 2).mean(), 1)})
    return rows


def gambar(df: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10})
    warna = {1: "#c8430f", 2: "#f7a27a", 3: "#cfd4da", 4: "#7fb3ee", 5: "#257de0"}
    nama = {1: "1 sangat tidak setuju", 2: "2 tidak setuju", 3: "3 netral", 4: "4 setuju", 5: "5 sangat setuju"}
    pct = pd.DataFrame({k: [100 * (df[it] == k).mean() for it in ITEMS] for k in range(1, 6)}, index=ITEMS)
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    y = np.arange(len(ITEMS))[::-1]
    kiri = np.zeros(len(ITEMS))
    for k in range(1, 6):
        ax.barh(y, pct[k], left=kiri, color=warna[k], edgecolor="white", linewidth=1.2, height=0.68, label=nama[k])
        for yi, l, w in zip(y, kiri, pct[k]):
            if w >= 7:
                ax.text(l + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=8.5,
                        color="white" if k in (1, 5) else "#191919")
        kiri += pct[k].to_numpy()
    ax.set_yticks(y)
    ax.set_yticklabels([f"P{i}" for i in range(1, 8)])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Persentase responden (n = 30)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#666666")
    ax.tick_params(length=0)
    ax.legend(ncol=5, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.16), handlelength=1.1,
              columnspacing=0.9)
    fig.savefig(OUT / "likert_distribusi.png", dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    df[ITEMS] = df[ITEMS].astype(int)
    assert df[ITEMS].isin(range(1, 6)).all().all(), "skor di luar 1-5"
    df["skor"] = df[ITEMS].mean(axis=1)

    butir = ringkas(df, "Semua responden", "semua")
    for g, d in df.groupby("kelompok"):
        butir += ringkas(d, g, "kelompok")
    for g, d in df.groupby("uji_coba"):
        butir += ringkas(d, g, "uji_coba")
    pd.DataFrame(butir).to_csv(OUT / "kuesioner_per_butir.csv", index=False, encoding="utf-8")

    ring = []
    for grup, kolom in [("semua", None), ("kelompok", "kelompok"), ("uji_coba", "uji_coba")]:
        parts = [("Semua responden", df)] if kolom is None else list(df.groupby(kolom))
        for label, d in parts:
            m = d["skor"].mean()
            ring.append({"grup": grup, "label": label, "n": len(d), "skor_rata_rata": round(m, 2),
                         "sd": round(d["skor"].std(ddof=1), 2), "kategori": kategori(m),
                         "setuju_semua_butir_pct": round(100 * (d[ITEMS] >= 4).to_numpy().mean(), 1),
                         "cronbach_alpha": round(cronbach_alpha(d[ITEMS]), 2) if kolom is None else ""})
    pd.DataFrame(ring).to_csv(OUT / "kuesioner_ringkasan.csv", index=False, encoding="utf-8")

    profil = []
    for kolom in ["kelompok", "peran", "pengalaman_lab", "pengalaman_hitung_jenis", "uji_coba"]:
        for nilai, n in df[kolom].value_counts().items():
            profil.append({"variabel": kolom, "kategori": nilai, "n": int(n), "persen": round(100 * n / len(df), 1)})
    pd.DataFrame(profil).to_csv(OUT / "kuesioner_profil.csv", index=False, encoding="utf-8")

    tema = df["tema"].str.split(";").explode()
    tema = tema[tema != ""].value_counts()
    pd.DataFrame({"kode": tema.index, "tema": [TEMA[k] for k in tema.index], "responden": tema.to_numpy()}).to_csv(
        OUT / "kuesioner_tema.csv", index=False, encoding="utf-8")

    gambar(df)
    print(pd.DataFrame(ring).to_string(index=False))
    print(f"Tertulis di {OUT}")


if __name__ == "__main__":
    sys.exit(main())
