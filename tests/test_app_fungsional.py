"""Pengujian fungsional (black-box) aplikasi Streamlit lewat peramban.

Butuh: pip install playwright (memakai Microsoft Edge yang sudah terpasang) dan
dataset hasil notebook 01 (WBC_DATASET_DIR) untuk citra uji.

Jalankan aplikasi dulu, lalu jalankan skrip ini dari akar repositori:
  streamlit run src/app/streamlit_app.py --server.headless true --server.port 8599
  python tests/test_app_fungsional.py

Hasil ditulis ke outputs/app_test/hasil_uji_fungsional.json.
"""

from __future__ import annotations

import collections
import csv
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wbc.config import DATASET_DIR, OUTPUTS_ROOT  # noqa: E402

URL = "http://127.0.0.1:8599"
IMG_A = DATASET_DIR / "images" / "test" / "95-7-24-2_20161015_192057.jpg"
IMG_B = DATASET_DIR / "images" / "test" / "95-7-24-2_20161015_192139.jpg"
FIVE = ["Neutrophil", "Lymphocyte", "Monocyte", "Eosinophil", "Basophil"]
results: list[dict] = []


def record(code, scenario, expected, actual, passed):
    results.append({"kode": code, "skenario": scenario, "diharapkan": expected, "hasil": actual, "lulus": bool(passed)})
    print(code, "LULUS" if passed else "GAGAL", "|", scenario, "|", actual)


def settle(page, seconds=2.0):
    """Tunggu sampai Streamlit selesai menjalankan ulang skrip."""
    time.sleep(0.8)
    page.wait_for_function("() => !document.querySelector('[data-testid=stStatusWidget]')?.innerText.includes('Running')",
                           timeout=180000)
    time.sleep(seconds)


def form_counts(page):
    return {n: int(page.get_by_label(f"Jumlah {n}").input_value()) for n in FIVE}


def crop_counts(page):
    """Jumlah potongan sel per kelas, dibaca dari keterangan di bawah setiap potongan."""
    text = page.locator("[data-testid=stMain]").inner_text()
    found = collections.Counter(re.findall(r"(Neutrophil|Lymphocyte|Monocyte|Eosinophil|Basophil)\s*\n?\s*Conf: [01]\.\d\d", text))
    return {n: found.get(n, 0) for n in FIVE}


def download_csv(page):
    with page.expect_download() as info:
        page.get_by_role("button", name="Unduh Laporan Resmi").click()
    # Isi diambil dari URL unduhan, karena rerun Streamlit dapat membatalkan berkas sementara peramban.
    text = page.request.get(info.value.url).text()
    rows = list(csv.DictReader(text.splitlines()))
    return {r["Jenis Sel"]: int(r["Jumlah"]) for r in rows}


def upload(page, path):
    page.set_input_files("input[type=file]", str(path))
    settle(page)


def predict(page):
    page.get_by_role("button", name="Jalankan Prediksi YOLO").click()
    page.get_by_text("Deteksi objek selesai").wait_for(timeout=180000)
    settle(page)


def set_confidence(page, key):
    page.get_by_role("slider").first.focus()
    page.keyboard.press(key)
    settle(page, 1.0)


def rerun_prediction(page):
    page.get_by_role("button", name="Perbarui Prediksi").click()
    settle(page, 3.0)


def main():
    tmp = Path(tempfile.mkdtemp())
    blank, note = tmp / "kosong.png", tmp / "catatan.txt"
    Image.new("RGB", (1200, 900), (235, 225, 230)).save(blank)
    note.write_text("bukan citra", encoding="utf-8")

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1366, "height": 900}, accept_downloads=True)
        page.goto(URL)
        page.wait_for_selector("input[type=file]", state="attached", timeout=180000)
        settle(page)

        title = page.get_by_text("Sistem Deteksi dan Klasifikasi Sel Darah Putih").count()
        record("F01", "Membuka aplikasi", "Judul dan pengunggah berkas tampil",
               "Judul dan pengunggah tampil" if title else "Judul tidak tampil", title)

        upload(page, note)
        rejected = page.get_by_role("button", name="Jalankan Prediksi YOLO").count() == 0
        record("F02", "Mengunggah berkas bukan citra (.txt)", "Berkas ditolak",
               "Berkas ditolak, tombol prediksi tidak muncul" if rejected else "Berkas diterima", rejected)
        page.reload()
        page.wait_for_selector("input[type=file]", state="attached", timeout=180000)
        settle(page)

        upload(page, IMG_A)
        page.get_by_role("button", name="Jalankan Prediksi YOLO").wait_for(timeout=60000)
        ready = page.get_by_role("button", name="Jalankan Prediksi YOLO").count() == 1
        record("F03", "Mengunggah citra JPG", "Pratinjau dan tombol prediksi tampil",
               "Pratinjau dan tombol tampil" if ready else "Tombol tidak tampil", ready)

        predict(page)
        first, crops = form_counts(page), crop_counts(page)
        same = first == crops and sum(first.values()) > 0
        record("F04", "Menjalankan prediksi", "Kotak deteksi, potongan sel, dan hitungan yang sama tampil",
               f"{sum(first.values())} leukosit; form dan potongan sel {'sama' if first == crops else 'berbeda'}", same)

        set_confidence(page, "End")
        rerun_prediction(page)
        high, high_crops = form_counts(page), crop_counts(page)
        record("F05", "Menaikkan confidence ke 1,00 lalu memperbarui prediksi",
               "Form koreksi mengikuti hasil prediksi baru",
               f"Potongan sel: {sum(high_crops.values())}; angka di form: {sum(high.values())}", high == high_crops)

        page.get_by_text("Riwayat Pemrosesan", exact=True).click()
        settle(page)
        page.get_by_text("Deteksi Sel", exact=True).click()
        page.wait_for_selector("input[type=file]", state="attached")
        settle(page)
        page.reload()
        page.wait_for_selector("input[type=file]", state="attached", timeout=180000)
        settle(page)

        upload(page, IMG_A)
        predict(page)
        base = form_counts(page)
        edited = dict(base, Neutrophil=base["Neutrophil"] + 1)
        box = page.get_by_label("Jumlah Neutrophil")
        box.fill(str(edited["Neutrophil"]))
        box.press("Enter")
        settle(page)
        page.get_by_role("button", name="Simpan & Perbarui Total").click()
        settle(page, 3.0)
        saved = download_csv(page)
        record("F06", "Mengoreksi jumlah sel lalu menyimpan", "Nilai tersimpan sama dengan nilai koreksi",
               f"Neutrofil model {base['Neutrophil']}, dikoreksi {edited['Neutrophil']}, tersimpan {saved['Neutrophil']}",
               saved == edited)

        page.reload()
        page.wait_for_selector("input[type=file]", state="attached", timeout=180000)
        settle(page)
        # Sesi baru setelah muat ulang: simpan dua citra berurutan untuk menguji akumulasi.
        totals = collections.Counter()
        for path in (IMG_A, IMG_B):
            upload(page, path)
            predict(page)
            totals.update(form_counts(page))
            page.get_by_role("button", name="Simpan & Perbarui Total").click()
            settle(page, 3.0)
        page.get_by_text("Akumulasi Keseluruhan Sesi").click()
        settle(page, 3.0)
        acc = download_csv(page)
        ok = all(acc[n] == totals[n] for n in FIVE)
        record("F07", "Akumulasi dua citra", "Total sama dengan jumlah kedua citra",
               f"Total tampil {sum(acc.values())}, jumlah dua citra {sum(totals.values())}", ok)
        record("F08", "Mengunduh laporan CSV", "Berkas CSV berisi lima jenis leukosit",
               f"CSV berisi {len(acc)} baris jenis sel", sorted(acc) == sorted(FIVE))

        page.get_by_text("Riwayat Pemrosesan", exact=True).click()
        settle(page)
        entries = page.locator("[data-testid=stExpander] summary").all_inner_texts()
        record("F09", "Membuka halaman riwayat", "Dua sampel tersimpan tampil",
               f"{len(entries)} sampel tampil", len(entries) == 2)

        page.get_by_role("button", name="Reset Seluruh Akumulasi").click()
        settle(page, 3.0)
        page.get_by_text("Riwayat Pemrosesan", exact=True).click()
        settle(page)
        empty = page.get_by_text("Belum ada rekam data").count() == 1
        record("F10", "Mengatur ulang akumulasi", "Riwayat kosong",
               "Riwayat kosong" if empty else "Riwayat masih terisi", empty)

        page.get_by_text("Deteksi Sel", exact=True).click()
        page.wait_for_selector("input[type=file]", state="attached")
        settle(page)
        upload(page, blank)
        predict(page)
        warned = page.get_by_text("Tidak ada komponen sel darah putih").count() == 1
        record("F11", "Memproses citra PNG tanpa leukosit", "Peringatan bahwa tidak ada sel terdeteksi",
               "Peringatan tampil" if warned else "Peringatan tidak tampil", warned)
        browser.close()

    out = OUTPUTS_ROOT / "app_test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "hasil_uji_fungsional.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{sum(r['lulus'] for r in results)}/{len(results)} lulus")


if __name__ == "__main__":
    main()
