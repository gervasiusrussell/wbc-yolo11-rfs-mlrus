"""Analisis hasil test set untuk Bab 4: metrik per kelas, galat hitung, per film, dan contoh kegagalan.

Tidak ada training. Skrip memuat tiga bobot di models/ dan melakukan inferensi pada
662 citra test dengan aturan yang sama seperti notebooks/04 dan uji_signifikansi.py
(confidence 0,25; NMS IoU 0,5; IoU pencocokan 0,5; hanya 5 kelas WBC).

Tambahan dibanding notebooks/04:
  - precision, recall, F1, MAE, dan RMSE per kelas;
  - confusion matrix 6x6 (5 kelas WBC + bukan leukosit);
  - metrik per film pada test set;
  - AP per kelas untuk 8 kelas (model.val pada split test);
  - posterior Bayesian bootstrap (Rubin, 1981) untuk selisih Macro F1 antarmodel.

Keluaran (di OUTPUTS_ROOT/eval_test/): berkas bab4_*.csv dan bab4_prediksi.json.

Jalankan dari akar repositori (butuh dataset hasil notebook 01, lihat .env.example):
  python src/wbc/analisis_bab4.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wbc.config import DATASET_DIR, MODEL_FILES, MODELS_DIR, OUTPUTS_ROOT, SEEDS  # noqa: E402
from wbc.uji_signifikansi import (ARMS, CONF_OP, IMGSZ, MATCH_IOU, NMS_IOU_OP, PAIRS, box_iou)  # noqa: E402

NAMES = ["Neutrophil", "Lymphocyte", "Monocyte", "Basophil", "Eosinophil", "Artifact", "Unknown", "Others"]
N_WBC = 5
BG = 5                # baris/kolom "bukan leukosit" pada confusion matrix
N_POSTERIOR = 20000   # jumlah sampel posterior Bayesian bootstrap
ROPE = 0.01           # selisih Macro F1 di bawah 1 poin dianggap setara secara praktis


def load_labels(path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Semua kotak ground truth (8 kelas) dalam piksel xyxy."""
    boxes, classes = [], []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
        classes.append(int(float(parts[0])))
    return np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(classes, dtype=int)


def match(pred_boxes, pred_cls, gt_boxes, gt_cls):
    """Greedy 1-ke-1 menurut urutan confidence; kembalikan pasangan (indeks prediksi -> indeks GT)."""
    iou = box_iou(pred_boxes, gt_boxes)
    used: set[int] = set()
    pairs: dict[int, int] = {}
    for p in range(len(pred_boxes)):
        best, best_iou = -1, MATCH_IOU
        for g in range(len(gt_boxes)):
            if g not in used and iou[p, g] >= best_iou:
                best, best_iou = g, iou[p, g]
        if best >= 0:
            used.add(best)
            pairs[p] = best
    return pairs


def predict(weights: Path, images: list[Path], device) -> list[dict]:
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out = []
    for path in images:
        img = cv2.imread(str(path))
        res = model.predict(img, imgsz=IMGSZ, conf=CONF_OP, iou=NMS_IOU_OP, device=device, verbose=False)[0]
        conf = res.boxes.conf.cpu().numpy()
        order = np.argsort(-conf)
        out.append({"boxes": res.boxes.xyxy.cpu().numpy()[order], "cls": res.boxes.cls.cpu().numpy().astype(int)[order],
                    "conf": conf[order], "shape": img.shape[:2]})
    return out


def score(preds: list[dict], truths: list[tuple]) -> dict:
    """TP/FP/FN dan jumlah sel per citra, confusion matrix, serta daftar kesalahan."""
    n = len(preds)
    tp, fp, fn, count_gt, count_pred = (np.zeros((n, N_WBC), dtype=int) for _ in range(5))
    cm = np.zeros((N_WBC + 1, N_WBC + 1), dtype=int)   # [asli, prediksi]
    fp_source = {"Artifact": 0, "Unknown": 0, "Others": 0, "Tanpa anotasi": 0, "Leukosit lain": 0, "Kotak ganda": 0}
    errors = []
    for i, (pred, (gt_boxes, gt_cls)) in enumerate(zip(preds, truths)):
        wbc = pred["cls"] < N_WBC
        pb, pc, conf = pred["boxes"][wbc], pred["cls"][wbc], pred["conf"][wbc]
        is_wbc = gt_cls < N_WBC
        gb, gc = gt_boxes[is_wbc], gt_cls[is_wbc]
        nb, nc = gt_boxes[~is_wbc], gt_cls[~is_wbc]
        count_gt[i] = np.bincount(gc, minlength=N_WBC)[:N_WBC]
        count_pred[i] = np.bincount(pc, minlength=N_WBC)[:N_WBC]
        pairs = match(pb, pc, gb, gc)
        for p in range(len(pb)):
            c = int(pc[p])
            if p in pairs:
                g = int(gc[pairs[p]])
                cm[g, c] += 1
                if g == c:
                    tp[i, c] += 1
                else:
                    fp[i, c] += 1
                    fn[i, g] += 1
                    fp_source["Leukosit lain"] += 1
                    errors.append({"i": i, "jenis": "salah kelas", "asli": NAMES[g], "prediksi": NAMES[c],
                                   "conf": float(conf[p]), "box": pb[p].tolist()})
                continue
            fp[i, c] += 1
            cm[BG, c] += 1
            overlap_wbc = box_iou(pb[p:p + 1], gb)
            overlap_non = box_iou(pb[p:p + 1], nb)
            if overlap_wbc.size and overlap_wbc.max() >= MATCH_IOU:
                source = "Kotak ganda"
            elif overlap_non.size and overlap_non.max() >= MATCH_IOU:
                source = NAMES[int(nc[int(overlap_non.argmax())])]
            else:
                source = "Tanpa anotasi"
            fp_source[source] += 1
            errors.append({"i": i, "jenis": "positif palsu", "asli": source, "prediksi": NAMES[c],
                           "conf": float(conf[p]), "box": pb[p].tolist()})
        matched = set(pairs.values())
        for g in range(len(gb)):
            if g not in matched:
                fn[i, int(gc[g])] += 1
                cm[int(gc[g]), BG] += 1
                errors.append({"i": i, "jenis": "tidak terdeteksi", "asli": NAMES[int(gc[g])], "prediksi": "-",
                               "conf": 0.0, "box": gb[g].tolist()})
    return {"tp": tp, "fp": fp, "fn": fn, "gt": count_gt, "pred": count_pred, "cm": cm,
            "fp_source": fp_source, "errors": errors}


def prf(tp, fp, fn):
    """Precision, recall, F1; nol bila penyebutnya nol."""
    tp, fp, fn = map(np.asarray, (tp, fp, fn))
    div = lambda a, b: np.divide(a, b, out=np.zeros(np.shape(a), dtype=float), where=b > 0)  # noqa: E731
    return div(tp, tp + fp), div(tp, tp + fn), div(2 * tp, 2 * tp + fp + fn)


def per_class_table(results: dict) -> pd.DataFrame:
    rows = []
    for arm, r in results.items():
        tp, fp, fn = (r[k].sum(axis=0) for k in ("tp", "fp", "fn"))
        p, rec, f1 = prf(tp, fp, fn)
        diff = r["pred"] - r["gt"]
        for c in range(N_WBC):
            rows.append({"skenario": arm, "kelas": NAMES[c], "sel_asli": int(r["gt"][:, c].sum()),
                         "tp": int(tp[c]), "fp": int(fp[c]), "fn": int(fn[c]), "precision": p[c], "recall": rec[c],
                         "f1": f1[c], "mae": np.abs(diff[:, c]).mean(), "rmse": float(np.sqrt((diff[:, c] ** 2).mean())),
                         "selisih_total": int(diff[:, c].sum())})
    return pd.DataFrame(rows)


def per_film_table(results: dict, films: np.ndarray) -> pd.DataFrame:
    rows = []
    for film in sorted(set(films)):
        mask = films == film
        for arm, r in results.items():
            tp, fp, fn = (r[k][mask].sum(axis=0) for k in ("tp", "fp", "fn"))
            gt = r["gt"][mask].sum(axis=0)
            _, _, f1 = prf(tp, fp, fn)
            total = prf(tp.sum(), fp.sum(), fn.sum())
            exact = (r["pred"][mask] == r["gt"][mask]).all(axis=1).mean()
            rows.append({"film": film, "skenario": arm, "citra": int(mask.sum()), "sel": int(gt.sum()),
                         "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()),
                         "precision": float(total[0]), "recall": float(total[1]), "f1_mikro": float(total[2]),
                         "citra_tepat_persen": 100 * exact})
    return pd.DataFrame(rows)


def bayesian_bootstrap(results: dict) -> pd.DataFrame:
    """Posterior selisih Macro F1: bobot citra ~ Dirichlet(1,...,1) (Rubin, 1981)."""
    rng = np.random.default_rng(SEEDS["bootstrap"])
    n = len(results["Baseline"]["tp"])
    f1 = {arm: np.empty(N_POSTERIOR) for arm in results}
    for start in range(0, N_POSTERIOR, 2000):
        weights = rng.dirichlet(np.ones(n), size=min(2000, N_POSTERIOR - start))
        for arm, r in results.items():
            _, _, value = prf(weights @ r["tp"], weights @ r["fp"], weights @ r["fn"])
            f1[arm][start:start + len(weights)] = value.mean(axis=1)
    rows = []
    for a, b in PAIRS:
        delta = f1[b] - f1[a]
        lo, hi = np.percentile(delta, [2.5, 97.5])
        rows.append({"selisih": f"{b} - {a}", "delta_rata": delta.mean(), "kred_bawah": lo, "kred_atas": hi,
                     "p_lebih_dari_0": (delta > 0).mean(), "p_lebih_baik": (delta > ROPE).mean(),
                     "p_setara": (np.abs(delta) <= ROPE).mean(), "p_lebih_buruk": (delta < -ROPE).mean()})
    return pd.DataFrame(rows)


def ap_eight_classes(weights: Path, arm: str, device, tmp: str) -> list[dict]:
    from ultralytics import YOLO

    res = YOLO(str(weights)).val(data=str(DATASET_DIR / "data.yaml"), split="test", imgsz=IMGSZ, batch=8,
                                 conf=0.001, iou=0.7, device=device, plots=False, verbose=False,
                                 project=tmp, name=arm, workers=0)
    return [{"skenario": arm, "kelas": NAMES[int(c)], "ap50": float(res.box.ap50[k]), "ap50_95": float(res.box.ap[k])}
            for k, c in enumerate(res.box.ap_class_index)]


def main() -> None:
    import torch

    device = 0 if torch.cuda.is_available() else "cpu"
    images = sorted((DATASET_DIR / "images" / "test").glob("*.*"))
    if not images:
        sys.exit(f"Citra test tidak ditemukan di {DATASET_DIR}. Atur WBC_DATASET_DIR (lihat .env.example).")
    films = np.array([p.stem.split("_")[0] for p in images])

    results, truths, raw = {}, None, {}
    for arm, key in ARMS.items():
        print(f"Inferensi {arm} pada {len(images)} citra ...")
        preds = predict(MODELS_DIR / MODEL_FILES[key], images, device)
        if truths is None:
            truths = [load_labels(DATASET_DIR / "labels" / "test" / f"{p.stem}.txt", d["shape"][1], d["shape"][0])
                      for p, d in zip(images, preds)]
        results[arm] = score(preds, truths)
        raw[arm] = {"fp_source": results[arm]["fp_source"], "cm": results[arm]["cm"].tolist(),
                    "errors": [{**e, "citra": images[e["i"]].name} for e in results[arm]["errors"]]}

    out = OUTPUTS_ROOT / "eval_test"
    out.mkdir(parents=True, exist_ok=True)
    per_class_table(results).to_csv(out / "bab4_per_kelas.csv", index=False, float_format="%.4f")
    per_film_table(results, films).to_csv(out / "bab4_per_film.csv", index=False, float_format="%.4f")
    bayesian_bootstrap(results).to_csv(out / "bab4_bayesian_bootstrap.csv", index=False, float_format="%.4f")
    (out / "bab4_prediksi.json").write_text(json.dumps(raw, indent=1), encoding="utf-8")

    rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for arm, key in ARMS.items():
            rows += ap_eight_classes(MODELS_DIR / MODEL_FILES[key], arm, device, tmp)
    pd.DataFrame(rows).to_csv(out / "bab4_ap_8kelas.csv", index=False, float_format="%.4f")
    print(f"Tersimpan di {out}")


if __name__ == "__main__":
    main()
