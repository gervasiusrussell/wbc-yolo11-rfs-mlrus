"""Verifikasi bahwa dataset YOLO hasil notebook 01 identik dengan split yang dilaporkan.

Membandingkan nama berkas di DATASET_DIR/images/{train,val,test} dengan daftar
di data/splits/{train,val,test}.txt, lalu memeriksa tidak ada Film ID (atau sesi
cml-baso) yang muncul di lebih dari satu split.

Jalankan dari akar repositori:
  python src/wbc/verify_splits.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wbc.config import DATASET_DIR, REPO_ROOT  # noqa: E402

SPLITS = ("train", "val", "test")
SPLIT_LISTS = REPO_ROOT / "data" / "splits"


def group_id(filename: str) -> str:
    """Film ID; untuk cml-baso ditambah tanggal sesi (YYYYMMDD), sama seperti notebook 01."""
    base = Path(filename).stem
    m = re.match(r"^(.+?)_(20\d{6})", base)
    if not m:
        return "unknown"
    film = m.group(1)
    return f"{film}_{m.group(2)}" if film.lower().startswith("cml-baso") else film


def main() -> int:
    ok = True
    groups: dict[str, set[str]] = {}
    for sp in SPLITS:
        expected = {ln.strip() for ln in (SPLIT_LISTS / f"{sp}.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}
        folder = DATASET_DIR / "images" / sp
        if not folder.is_dir():
            print(f"[GAGAL] folder tidak ditemukan: {folder}")
            return 1
        actual = {p.name for p in folder.iterdir() if p.is_file()}
        missing, extra = expected - actual, actual - expected
        status = "OK" if not missing and not extra else "GAGAL"
        ok &= status == "OK"
        print(f"[{status}] {sp:5s} laporan={len(expected):5d}  dataset={len(actual):5d}  hilang={len(missing)}  lebih={len(extra)}")
        groups[sp] = {group_id(n) for n in actual}

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = groups[a] & groups[b]
        ok &= not inter
        print(f"[{'OK' if not inter else 'GAGAL'}] irisan grup {a}-{b}: {len(inter)}")
    print("Jumlah grup:", {sp: len(g) for sp, g in groups.items()})
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
