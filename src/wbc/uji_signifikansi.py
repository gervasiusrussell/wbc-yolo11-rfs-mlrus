"""Uji signifikansi: apakah ML-RUS / RFS berbeda nyata dari baseline pada test set?

Tidak ada training. Skrip memuat tiga bobot di models/, melakukan inferensi pada
662 citra test, mencocokkan prediksi dengan ground truth (5 kelas WBC), lalu:

  A. Wilcoxon signed-rank berpasangan pada galat per citra (FP + FN),
     dikoreksi Holm-Bonferroni untuk 3 perbandingan.
  B. Paired bootstrap 95% CI untuk selisih Macro F1 (1000 resampel, seed 42).

Logika pencocokan dan statistik sama dengan notebooks/04 (lapis 2 dan lapis 4).

Keluaran (di OUTPUTS_ROOT/eval_test/):
  lapis4_wilcoxon_holm.csv
  lapis4_bootstrap_macro_f1.csv
  lapis4_galat_per_citra.csv     data mentah yang diuji (662 baris per skenario)

Jalankan dari akar repositori (butuh dataset hasil notebook 01, lihat .env.example):
  python src/wbc/uji_signifikansi.py
  python src/wbc/uji_signifikansi.py --limit 20     # uji coba cepat, tidak menulis berkas
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wbc.config import DATASET_DIR, MODEL_FILES, MODELS_DIR, OUTPUTS_ROOT, SEEDS  # noqa: E402

ARMS = {"Baseline": "baseline", "ML-RUS": "mlrus_p25", "RFS": "rfs_t0p25"}
PAIRS = [("Baseline", "ML-RUS"), ("Baseline", "RFS"), ("ML-RUS", "RFS")]

WBC_IDS = [0, 1, 2, 3, 4]   # Neutrophil, Lymphocyte, Monocyte, Basophil, Eosinophil
IMGSZ = 640
CONF_OP = 0.25              # ambang operasional tetap (tidak di-tuning pada test)
NMS_IOU_OP = 0.50
MATCH_IOU = 0.50
ALPHA = 0.05
N_BOOT = 1000


def box_iou(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float32)
    a1 = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    a2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
    lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    return inter / np.clip(a1[:, None] + a2[None, :] - inter, 1e-6, None)


def load_gt(txt_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Kotak ground truth 5 kelas WBC dalam piksel (xyxy)."""
    boxes, classes = [], []
    if txt_path.is_file():
        for line in txt_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c = int(float(parts[0]))
            if c in WBC_IDS:
                xc, yc, bw, bh = map(float, parts[1:5])
                boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
                classes.append(c)
    return np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(classes, dtype=int)


def match_image(pb: np.ndarray, pc: np.ndarray, gt_b: np.ndarray, gt_c: np.ndarray):
    """Greedy 1-ke-1 menurut urutan confidence; kembalikan TP, FP, FN per kelas."""
    tp, fp, fn = (np.zeros(5, dtype=int) for _ in range(3))
    iou = box_iou(pb, gt_b)
    matched: set[int] = set()
    for p_i in range(len(pb)):
        p_cls = int(pc[p_i])
        best_g, best_iou = -1, MATCH_IOU
        for g_i in range(len(gt_b)):
            if g_i not in matched and iou[p_i, g_i] >= best_iou:
                best_g, best_iou = g_i, iou[p_i, g_i]
        if best_g == -1:
            fp[p_cls] += 1
            continue
        matched.add(best_g)
        g_cls = int(gt_c[best_g])
        if g_cls == p_cls:
            tp[g_cls] += 1
        else:
            fn[g_cls] += 1
            fp[p_cls] += 1
    for g_i in range(len(gt_b)):
        if g_i not in matched:
            fn[int(gt_c[g_i])] += 1
    return tp, fp, fn


def evaluate(weights: Path, img_paths: list[Path], lbl_dir: Path, device) -> dict[str, np.ndarray]:
    """Inferensi satu model; kembalikan matriks (n_citra x 5) untuk TP, FP, FN."""
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out: dict[str, list] = {"tp": [], "fp": [], "fn": []}
    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt_b, gt_c = load_gt(lbl_dir / f"{img_path.stem}.txt", w, h)
        res = model.predict(img, imgsz=IMGSZ, conf=CONF_OP, iou=NMS_IOU_OP, device=device, verbose=False)[0]
        pb = res.boxes.xyxy.cpu().numpy()
        pc = res.boxes.cls.cpu().numpy().astype(int)
        cf = res.boxes.conf.cpu().numpy()
        keep = np.isin(pc, WBC_IDS)
        order = np.argsort(-cf[keep])
        tp, fp, fn = match_image(pb[keep][order], pc[keep][order], gt_b, gt_c)
        out["tp"].append(tp)
        out["fp"].append(fp)
        out["fn"].append(fn)
    return {k: np.array(v) for k, v in out.items()}


def wilcoxon_holm(results: dict) -> pd.DataFrame:
    rows = []
    for a, b in PAIRS:
        err_a = (results[a]["fp"] + results[a]["fn"]).sum(axis=1)
        err_b = (results[b]["fp"] + results[b]["fn"]).sum(axis=1)
        n_diff = int((err_a != err_b).sum())
        p = 1.0 if n_diff == 0 else float(wilcoxon(err_a, err_b, zero_method="wilcox").pvalue)
        rows.append({"perbandingan": f"{a} vs {b}", "mean_err_1": err_a.mean(), "mean_err_2": err_b.mean(),
                     "n_berbeda": n_diff, "p_raw": p})
    df = pd.DataFrame(rows)

    # Holm-Bonferroni: p terkecil dikali m, berikutnya m-1, dst. (dijaga monoton naik)
    m, running = len(df), 0.0
    p_holm = np.zeros(m)
    for rank, idx in enumerate(np.argsort(df["p_raw"].values)):
        running = max(running, min(1.0, df.loc[idx, "p_raw"] * (m - rank)))
        p_holm[idx] = running
    df["p_holm"] = p_holm
    df["signifikan"] = np.where(df["p_holm"] < ALPHA, "Ya", "Tidak")
    return df


def bootstrap_macro_f1(results: dict) -> pd.DataFrame:
    rng = np.random.default_rng(SEEDS["bootstrap"])
    n = len(results["Baseline"]["tp"])
    idx = rng.integers(0, n, size=(N_BOOT, n))  # indeks yang sama untuk semua skenario (paired)

    f1 = {}
    for arm, r in results.items():
        tp, fp, fn = (r[k][idx].sum(axis=1) for k in ("tp", "fp", "fn"))
        denom = 2 * tp + fp + fn
        f1[arm] = np.divide(2 * tp, denom, out=np.zeros(denom.shape), where=denom > 0).mean(axis=1)

    rows = []
    for a, b in PAIRS:
        delta = f1[b] - f1[a]
        lo, hi = np.percentile(delta, [2.5, 97.5])
        rows.append({"selisih": f"{b} - {a}", "delta_mean": delta.mean(), "ci_low": lo, "ci_high": hi,
                     "signifikan": "Ya" if (lo > 0 or hi < 0) else "Tidak"})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=0, help="pakai N citra pertama saja (uji coba, tidak menulis CSV)")
    ap.add_argument("--device", default=None, help="misal 0 atau cpu; default: GPU bila ada")
    args = ap.parse_args()

    img_dir, lbl_dir = DATASET_DIR / "images" / "test", DATASET_DIR / "labels" / "test"
    img_paths = sorted(img_dir.glob("*.*"))
    if not img_paths:
        sys.exit(f"Citra test tidak ditemukan di {img_dir}. Atur WBC_DATASET_DIR (lihat .env.example).")
    if args.limit:
        img_paths = img_paths[: args.limit]

    if args.device is None:
        import torch
        args.device = 0 if torch.cuda.is_available() else "cpu"

    results = {}
    for arm, key in ARMS.items():
        print(f"Inferensi {arm} pada {len(img_paths)} citra ...")
        results[arm] = evaluate(MODELS_DIR / MODEL_FILES[key], img_paths, lbl_dir, args.device)
        r = results[arm]
        print(f"  TP={r['tp'].sum()}  FP={r['fp'].sum()}  FN={r['fn'].sum()}")

    df_w, df_b = wilcoxon_holm(results), bootstrap_macro_f1(results)
    print("\nA. Wilcoxon signed-rank + Holm-Bonferroni (galat FP+FN per citra)")
    print(df_w.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nB. Paired bootstrap 95% CI selisih Macro F1 (B={N_BOOT}, seed={SEEDS['bootstrap']})")
    print(df_b.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if args.limit:
        print("\n--limit aktif: hasil hanya untuk uji coba, tidak ada berkas yang ditulis.")
        return

    out_dir = OUTPUTS_ROOT / "eval_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_w.to_csv(out_dir / "lapis4_wilcoxon_holm.csv", index=False, float_format="%.4f")
    df_b.to_csv(out_dir / "lapis4_bootstrap_macro_f1.csv", index=False, float_format="%.4f")
    pd.DataFrame([
        {"citra": p.stem, "skenario": arm,
         "tp": int(r["tp"][i].sum()), "fp": int(r["fp"][i].sum()), "fn": int(r["fn"][i].sum())}
        for arm, r in results.items() for i, p in enumerate(img_paths)
    ]).to_csv(out_dir / "lapis4_galat_per_citra.csv", index=False)
    print(f"\nTersimpan di {out_dir}. Perbarui log: python src/wbc/export_experiment_log.py")


if __name__ == "__main__":
    main()
