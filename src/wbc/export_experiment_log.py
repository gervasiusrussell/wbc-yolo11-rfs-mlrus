"""Bangun log eksperimen (Lampiran B) dari arsip run dan metadata.

Sumber:
  experiments/runs_metadata.yaml        -> narasi, parameter sampling, alasan pembatalan
  experiments/runs/<folder>/results.csv -> epoch, waktu, metrik validasi per epoch
  experiments/runs/<folder>/args.yaml   -> hyperparameter Ultralytics
  outputs/eval_test/*.csv               -> hasil test set (notebook 04)

Keluaran:
  experiments/experiment_log.csv        -> satu baris per run (mudah diolah)
  experiments/EXPERIMENT_LOG.md         -> versi terbaca manusia

Jalankan dari akar repositori:
  python src/wbc/export_experiment_log.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "experiments"
EVAL_DIR = REPO_ROOT / "outputs" / "eval_test"


def _time_segments(time_series: pd.Series) -> list[float]:
    """Waktu pada results.csv kumulatif tetapi direset saat training di-resume."""
    t = time_series.to_numpy()
    segs = [float(t[i]) for i in range(len(t) - 1) if t[i + 1] < t[i]]
    segs.append(float(t[-1]))
    return segs


def _run_row(meta: dict) -> dict:
    run_dir = EXP_DIR / "runs" / meta["folder"]
    df = pd.read_csv(run_dir / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))

    # Ultralytics 8.4.220: fitness = mAP50-95 saja (bobot [P, R, mAP50, mAP50-95] = [0, 0, 0, 1])
    best = int(df["metrics/mAP50-95(B)"].idxmax())
    segs = _time_segments(df["time"])
    epochs_run = int(df["epoch"].iloc[-1])
    patience = int(args.get("patience") or 0)
    early = epochs_run < int(args["epochs"])

    row = {
        "id": meta["id"],
        "folder": meta["folder"],
        "status": meta["status"],
        "model": meta["model"],
        "dataset": meta["dataset"],
        "train_images": meta["train_images"],
        "sampling": meta["sampling"],
        "parameter_sampling": meta["parameter_sampling"],
        "epochs_configured": int(args["epochs"]),
        "epochs_run": epochs_run,
        "early_stopped": early,
        "best_epoch": int(df["epoch"].iloc[best]),
        "patience": patience,
        "batch": int(args["batch"]),
        "imgsz": int(args["imgsz"]),
        "optimizer": meta["optimizer_efektif"],
        "seed": int(args["seed"]),
        "deterministic": bool(args["deterministic"]),
        "train_time_s": round(sum(segs)),
        "train_time_h": round(sum(segs) / 3600, 2),
        "time_segments_s": "+".join(str(round(s)) for s in segs),
        "val_precision": round(float(df["metrics/precision(B)"].iloc[best]), 4),
        "val_recall": round(float(df["metrics/recall(B)"].iloc[best]), 4),
        "val_mAP50": round(float(df["metrics/mAP50(B)"].iloc[best]), 4),
        "val_mAP50_95": round(float(df["metrics/mAP50-95(B)"].iloc[best]), 4),
        "notebook": meta["notebook"],
        "catatan": " ".join(str(meta.get("catatan", "")).split()),
        "alasan_dibatalkan": " ".join(str(meta.get("alasan_dibatalkan", "")).split()),
    }

    test = meta.get("test")
    if test:
        a8 = test["all8"]
        row.update({"test_precision_8cls": a8["P"], "test_recall_8cls": a8["R"],
                    "test_mAP50_8cls": a8["mAP50"], "test_mAP50_95_8cls": a8["mAP50_95"]})
        m = pd.read_csv(EVAL_DIR / "lapis1_map_summary.csv").set_index("Skenario").loc[test["skenario"]]
        o = pd.read_csv(EVAL_DIR / "lapis23_operational_counting.csv").set_index("Skenario").loc[test["skenario"]]
        row.update({
            "test_macro_mAP50_5wbc": round(float(m["Macro_mAP50 (5WBC)"]), 4),
            "test_macro_mAP50_95_5wbc": round(float(m["Macro_mAP50-95 (5WBC)"]), 4),
            "test_minority_mAP50_95": round(float(m["Minority_mAP50-95"]), 4),
            "test_macro_F1_5wbc": round(float(o["Macro_F1"]), 4),
            "test_minority_F1": round(float(o["Min_F1(M/B/E)"]), 4),
            "test_total_FP": int(o["Total_FP"]),
            "test_mean_MAE_5cls": round(float(o["Mean_MAE_5cls"]), 4),
            "test_exact_image_pct": round(float(o["ExactImg(%)"]), 2),
        })
    return row


def _fmt_time(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    return f"{h} j {rem // 60:02d} m"


def _significance_section() -> list[str]:
    """Uji signifikansi pada test set (keluaran src/wbc/uji_signifikansi.py)."""
    w = pd.read_csv(EVAL_DIR / "lapis4_wilcoxon_holm.csv")
    b = pd.read_csv(EVAL_DIR / "lapis4_bootstrap_macro_f1.csv")
    md = ["## 3. Uji signifikansi (test set, n = 662 citra)\n",
          "Dihitung oleh `src/wbc/uji_signifikansi.py`.\n",
          "Wilcoxon signed-rank berpasangan pada galat per citra (FP + FN), dikoreksi Holm-Bonferroni (3 perbandingan), alpha = 0,05.\n",
          "| Perbandingan | Rata-rata galat 1 | Rata-rata galat 2 | Citra yang berbeda | p mentah | p Holm | Signifikan |",
          "|---|---|---|---|---|---|---|"]
    for _, r in w.iterrows():
        md.append(f"| {r['perbandingan']} | {r['mean_err_1']:.4f} | {r['mean_err_2']:.4f} | {int(r['n_berbeda'])} | "
                  f"{r['p_raw']:.4f} | {r['p_holm']:.4f} | {r['signifikan']} |")
    md += ["\nPaired bootstrap (1000 resampel, seed 42) untuk selisih Macro F1 5 WBC. Signifikan bila CI 95% tidak memuat 0.\n",
           "| Selisih | Rata-rata | CI 95% | Signifikan |", "|---|---|---|---|"]
    for _, r in b.iterrows():
        md.append(f"| {r['selisih']} | {r['delta_mean']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['signifikan']} |")
    md += ["\n**Kesimpulan:** baik ML-RUS maupun RFS **tidak berbeda signifikan dari baseline**. Satu-satunya perbedaan "
           "signifikan adalah RFS lebih baik daripada ML-RUS.\n",
           "Keterbatasan: satu seed training per skenario; citra dari preparat yang sama diperlakukan independen; "
           "mAP tidak diuji; tidak signifikan berarti belum terbukti ada beda, bukan terbukti sama.\n"]
    return md


def build() -> None:
    meta = yaml.safe_load((EXP_DIR / "runs_metadata.yaml").read_text(encoding="utf-8"))
    rows = [_run_row(r) for r in meta["runs"]]
    df = pd.DataFrame(rows)
    df.to_csv(EXP_DIR / "experiment_log.csv", index=False, encoding="utf-8")

    env = meta["environment"]
    md: list[str] = []
    md.append("# Log Eksperimen (Lampiran B)\n")
    md.append("Dibangkitkan otomatis oleh `src/wbc/export_experiment_log.py` dari `experiments/runs_metadata.yaml` "
              "dan arsip run di `experiments/runs/`. Tabel mentah: [`experiment_log.csv`](experiment_log.csv). "
              "Alasan pemilihan parameter P dan t: [`PARAMETER_SELECTION.md`](PARAMETER_SELECTION.md).\n")
    md.append("Mencakup tiga eksperimen penelitian: baseline, ML-RUS (undersampling), dan RFS (oversampling).\n")
    md.append("Run juga dapat dilihat di MLflow lewat `src/wbc/import_to_mlflow.py` (impor setelah training dari "
              "`results.csv` dan `args.yaml`, bukan logging saat training; cara pakai di README).\n")

    md.append("## 1. Ringkasan run\n")
    md.append("| ID | Status | Model | Sampling | Citra train | Epoch (terbaik/jalan) | Waktu training | Val mAP50-95 | Seed |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        md.append(f"| {r['id']} | {r['status']} | {r['model'].split(' (')[0]} | {r['sampling']} | {r['train_images']} | "
                  f"{r['best_epoch']}/{r['epochs_run']} | {_fmt_time(r['train_time_s'])} | {r['val_mAP50_95']:.4f} | {r['seed']} |")
    md.append("\nMetrik val diambil pada epoch terbaik (kriteria Ultralytics 8.4.220: mAP50-95 tertinggi) untuk 8 kelas "
              "(5 WBC + Artifact, Unknown, Others).\n")

    final = [r for r in rows if "test_mAP50_95_8cls" in r]
    md.append("## 2. Hasil test set (662 citra, notebook 04)\n")
    md.append("| ID | mAP50 (8 kelas) | mAP50-95 (8 kelas) | Macro mAP50-95 (5 WBC) | Minority mAP50-95 | Macro F1 (5 WBC) | Minority F1 | Total FP | Mean MAE (5 kelas) |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for r in final:
        md.append(f"| {r['id']} | {r['test_mAP50_8cls']:.3f} | {r['test_mAP50_95_8cls']:.3f} | {r['test_macro_mAP50_95_5wbc']:.4f} | "
                  f"{r['test_minority_mAP50_95']:.4f} | {r['test_macro_F1_5wbc']:.4f} | {r['test_minority_F1']:.4f} | "
                  f"{r['test_total_FP']} | {r['test_mean_MAE_5cls']:.4f} |")
    md.append("\nConf=0,25, IoU pencocokan=0,5, NMS IoU=0,5 (dikunci, tanpa tuning pada test). "
              "Minority = Monocyte, Basophil, Eosinophil. Detail per kelas: `outputs/eval_test/`.\n")

    md.extend(_significance_section())

    md.append("## 4. Lingkungan dan seed\n")
    md.append("| Komponen | Nilai |\n|---|---|")
    for k, v in env["hardware"].items():
        md.append(f"| {k} | {v} |")
    md.append(f"| OS | {env['os']} |")
    for k, v in env["software"].items():
        md.append(f"| {k} | {v} |")
    md.append("")
    md.append("| Seed | Nilai |\n|---|---|")
    for k, v in env["seed"].items():
        md.append(f"| {k} | {v} |")
    md.append("")

    md.append("## 5. Detail run\n")
    for r, m in zip(rows, meta["runs"]):
        md.append(f"### {r['id']} · `{m['nama']}` ({r['status']})\n")
        md.append(f"- **Tujuan:** {m['tujuan']}")
        md.append(f"- **Model:** {r['model']}")
        md.append(f"- **Dataset:** {r['dataset']}; citra train: {r['train_images']}")
        md.append(f"- **Sampling:** {r['sampling']} ({r['parameter_sampling']})")
        md.append(f"- **Hyperparameter:** epochs={r['epochs_configured']}, patience={r['patience']}, batch={r['batch']}, "
                  f"imgsz={r['imgsz']}, optimizer={r['optimizer']}, seed={r['seed']}, deterministic={r['deterministic']}; "
                  "augmentasi bawaan Ultralytics (mosaic=1.0, fliplr=0.5, hsv_h/s/v=0.015/0.7/0.4, scale=0.5, translate=0.1). "
                  "Daftar lengkap: `runs/" + r["folder"] + "/args.yaml`")
        md.append(f"- **Epoch:** {r['epochs_run']} dari {r['epochs_configured']} (early stopping: {'ya' if r['early_stopped'] else 'tidak'}), terbaik di epoch {r['best_epoch']}")
        md.append(f"- **Waktu training:** {_fmt_time(r['train_time_s'])} ({r['time_segments_s']} detik)")
        md.append(f"- **Val (epoch terbaik):** P={r['val_precision']:.4f}, R={r['val_recall']:.4f}, mAP50={r['val_mAP50']:.4f}, mAP50-95={r['val_mAP50_95']:.4f}")
        if "test_mAP50_95_8cls" in r:
            md.append(f"- **Test:** mAP50={r['test_mAP50_8cls']:.3f}, mAP50-95={r['test_mAP50_95_8cls']:.3f} (8 kelas); "
                      f"Macro F1 5 WBC={r['test_macro_F1_5wbc']:.4f}; MAE rata-rata={r['test_mean_MAE_5cls']:.4f}")
        md.append(f"- **Notebook:** `{r['notebook']}`")
        if r["catatan"]:
            md.append(f"- **Catatan:** {r['catatan']}")
        if r["alasan_dibatalkan"]:
            md.append(f"- **Alasan dibatalkan:** {r['alasan_dibatalkan']}")
        md.append(f"- **Artefak:** [`runs/{r['folder']}/`](runs/{r['folder']}/) (args.yaml, results.csv, kurva, confusion matrix)\n")

    md.append("## 6. Eksperimen dan audit data\n")
    md.append("| ID | Eksperimen | Notebook | Hasil | Status |\n|---|---|---|---|---|")
    for a in meta["audits"]:
        md.append(f"| {a['id']} | {a['nama']} | `{a['notebook']}` | {a['hasil']} | {a.get('status', 'dipakai')} |")
    md.append("")

    md.append("## 7. Cara memperbarui\n")
    md.append("1. Tambahkan folder run baru di `experiments/runs/<nama>/` (salin `args.yaml`, `results.csv`, gambar kurva).")
    md.append("2. Tambahkan entri pada `experiments/runs_metadata.yaml`.")
    md.append("3. Jalankan `python src/wbc/export_experiment_log.py`.\n")

    (EXP_DIR / "EXPERIMENT_LOG.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Tertulis: {EXP_DIR / 'experiment_log.csv'} dan {EXP_DIR / 'EXPERIMENT_LOG.md'} ({len(rows)} run)")


if __name__ == "__main__":
    sys.exit(build())
