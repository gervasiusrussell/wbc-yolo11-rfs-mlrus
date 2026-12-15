# Aplikasi demo (Streamlit)

Antarmuka untuk mengunggah citra apusan darah tepi, menjalankan deteksi YOLO11m (bobot RFS), meninjau dan mengoreksi jumlah sel per jenis, lalu mengakumulasi hasil per sesi.

Fitur: slider confidence dan IoU (NMS), tampilan bounding box, potongan citra tiap sel, form koreksi jumlah, mode hitung "gambar saat ini" atau "akumulasi sesi", halaman riwayat, dan unduhan laporan CSV.

> Aplikasi ini adalah satu proses Streamlit yang memuat model langsung (tanpa backend API terpisah).

## Menjalankan

Dari akar repositori, setelah `pip install -r requirements.txt`:

```bash
pip install -r src/app/requirements.txt
streamlit run src/app/streamlit_app.py
```

Bobot default: `models/yolo11m_rfs_t0p25_best.pt`. Untuk memakai bobot lain, isi `WBC_APP_MODEL` (lihat `.env.example`).

## Catatan

- `requirements.txt` di folder ini disalin apa adanya dari repositori aplikasi aslinya; versi paketnya tidak dikunci. Untuk versi yang dikunci, pakai `requirements.txt` di akar repositori ditambah `streamlit` dan `plotly`.
- Repositori aplikasi aslinya terpisah (`gervasiusrussell/THESIS_WBC_APP`) dan berisi `streamlit_app.py` serta `best.pt` (identik dengan `yolo11m_rfs_t0p25_best.pt`, MD5 sama). Satu-satunya perubahan fungsional di salinan ini adalah lokasi bobot yang dapat diatur lewat variabel lingkungan.
- Aplikasi adalah alat bantu, bukan pengganti diagnosis tenaga medis.
