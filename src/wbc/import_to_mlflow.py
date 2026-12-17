"""Impor arsip eksperimen ke MLflow (tanpa training ulang).

Training asli berjalan tanpa tool tracking. Skrip ini membaca arsip yang sudah
ada di repositori lalu mengisinya ke MLflow, sehingga run bisa dibandingkan
lewat UI. Ini adalah IMPOR SETELAH KEJADIAN, bukan logging saat training.

Sumber (semua sudah ada di repositori):
  experiments/runs_metadata.yaml        -> metadata, status, alasan pembatalan
  experiments/runs/<folder>/args.yaml   -> hyperparameter -> params
  experiments/runs/<folder>/results.csv -> metrik per epoch -> metrics (step = epoch)
  outputs/eval_test/*.csv               -> metrik test dan uji signifikansi (Exp A/B/C)
  experiments/runs/<folder>/*.png       -> artefak (kurva, confusion matrix)

Penyimpanan (tidak di-commit, dibuat ulang lewat skrip ini):
  mlflow.db    -> backend SQLite
  mlartifacts/ -> artefak

Jalankan dari akar repositori:
  pip install -r requirements-tracking.txt
  python src/wbc/import_to_mlflow.py
  mlflow ui --backend-store-uri sqlite:///mlflow.db     # buka http://127.0.0.1:5000
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

try:
    import mlflow
except ImportError:
    sys.exit("MLflow belum terpasang. Jalankan: pip install -r requirements-tracking.txt")

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "experiments"
EVAL_DIR = REPO_ROOT / "outputs" / "eval_test"
EXPERIMENT_NAME = "wbc-yolo11-rfs-mlrus"
TRACKING_URI = f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_DIR = (REPO_ROOT / "mlartifacts").as_uri()

ARTIFACT_GLOB = ("*.png", "args.yaml", "results.csv")


def _clean_key(name: str) -> str:
    """MLflow hanya mengizinkan huruf, angka, _ - . spasi : /."""
    return (
        name.replace("(B)", "").replace("(", "").replace(")", "")
        .replace(" ", "_").replace("%", "pct")
    )


def _scenario_rows(df: pd.DataFrame, run_id: str) -> pd.Series | None:
    """Ambil baris CSV evaluasi test untuk skenario 'Exp A/B/C'."""
    hit = df[df["Skenario"].str.startswith(run_id)]
    return hit.iloc[0] if len(hit) else None


def _log_test_metrics(meta: dict) -> None:
    run_id = meta["id"]
    summary = pd.read_csv(EVAL_DIR / "lapis1_map_summary.csv")
    oper = pd.read_csv(EVAL_DIR / "lapis23_operational_counting.csv")
    per_class = pd.read_csv(EVAL_DIR / "lapis1_map_per_class.csv")

    for df, prefix in ((summary, "test"), (oper, "test")):
        row = _scenario_rows(df, run_id)
        if row is None:
            continue
        for col, val in row.items():
            if col == "Skenario":
                continue
            mlflow.log_metric(f"{prefix}/{_clean_key(col)}", float(val))

    for col in per_class.columns[1:]:
        if not col.startswith(run_id):
            continue
        metric = "AP50-95" if col.endswith("AP50-95") else "AP50"
        for _, r in per_class.iterrows():
            mlflow.log_metric(f"test_per_class/{metric}/{r['Kelas']}", float(r[col]))


def _import_run(meta: dict) -> None:
    run_dir = EXP_DIR / "runs" / meta["folder"]
    args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8")) or {}
    results = pd.read_csv(run_dir / "results.csv")
    results.columns = [c.strip() for c in results.columns]

    with mlflow.start_run(run_name=f"{meta['id']} - {meta['folder']}"):
        mlflow.set_tags({
            "status": meta.get("status", ""),
            "id": meta["id"],
            "nama_run_asli": meta.get("nama", ""),
            "sampling": meta.get("sampling", ""),
            "dataset": meta.get("dataset", ""),
            "sumber": "impor setelah kejadian dari results.csv dan args.yaml (bukan logging saat training)",
        })
        mlflow.log_params({k: str(v)[:500] for k, v in args.items()})
        mlflow.log_params({
            "sampling_parameter": str(meta.get("parameter_sampling", "-")),
            "train_images": str(meta.get("train_images", "")),
            "optimizer_efektif": str(meta.get("optimizer_efektif", "")),
        })

        for _, row in results.iterrows():
            step = int(row["epoch"])
            for col in results.columns:
                if col in ("epoch", "time"):
                    continue
                mlflow.log_metric(_clean_key(col), float(row[col]), step=step)

        mlflow.log_metric("epochs_tercatat", float(len(results)))
        mlflow.log_metric("best_val_mAP50-95", float(results["metrics/mAP50-95(B)"].max()))

        if meta["id"] in ("Exp A", "Exp B", "Exp C"):
            _log_test_metrics(meta)
            for f in sorted(EVAL_DIR.glob("lapis4_*.csv")):
                mlflow.log_artifact(str(f), artifact_path="uji_signifikansi")

        for pattern in ARTIFACT_GLOB:
            for f in sorted(run_dir.glob(pattern)):
                mlflow.log_artifact(str(f))


def main() -> None:
    meta = yaml.safe_load((EXP_DIR / "runs_metadata.yaml").read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=ARTIFACT_DIR)
    mlflow.set_experiment(EXPERIMENT_NAME)

    existing = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME])
    if len(existing):
        sys.exit(
            "Experiment sudah terisi. Hapus mlflow.db dan mlartifacts/ lalu jalankan ulang "
            "agar tidak terjadi duplikasi."
        )

    for run in meta["runs"]:
        _import_run(run)
        print(f"diimpor: {run['id']} ({run['folder']})")
    print(f"\nSelesai. Buka UI: mlflow ui --backend-store-uri {TRACKING_URI}")


if __name__ == "__main__":
    main()
