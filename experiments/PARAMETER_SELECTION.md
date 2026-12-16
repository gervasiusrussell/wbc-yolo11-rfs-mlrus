# Alasan Pemilihan Parameter: ML-RUS P = 25% dan RFS t = 0,25

Dokumen ini mencatat alasan penulis memilih kedua parameter. Seluruh angka pada dokumen ini sudah dicocokkan dengan output notebook `02a_train_rfs_oversampling` dan `02b_train_mlrus_undersampling` (split train 4.538 citra).

> **Catatan sebelum dikutip di naskah**
> 1. Grid P ∈ {10%, 20%, 25%} pada Charte et al. (2015) **sudah diverifikasi ke paper** (bagian 5.1). Perlu diperhatikan: di paper tersebut **ML-RUS 10% adalah konfigurasi undersampling terbaik**, dan 25% berperingkat paling rendah di antara ketiga nilai ML-RUS (Table 2). Paper ini tidak boleh dikutip sebagai rekomendasi untuk P = 25%.
> 2. Bagian 1, alasan 4 memakai hasil test set sebagai pembenaran. Karena parameter dinyatakan dipilih tanpa menyentuh val/test, poin itu hanya boleh diposisikan sebagai konfirmasi setelah fakta, bukan dasar pemilihan.
> 3. Nilai t yang dipakai melatih Exp C sudah diverifikasi dari `experiments/runs/expC_rfs_t0p25/` dan manifest `train_rfs_t0p25.txt`: **t = 0,25**.

Pemilihan P = 25% pada ML-RUS dan t = 0,25 pada RFS sama-sama diturunkan melalui kalibrasi berbasis data (*data-driven calibration*) pada split Train (4.538 citra) tanpa menyentuh val maupun test. Keduanya dipilih untuk memaksimalkan koreksi ketimpangan kelas secara aman tanpa merusak representasi visual dataset.

---

## 1. Mengapa P = 25% pada ML-RUS (undersampling)

Pada ML-RUS (Charte et al., 2015), kelas dengan IRLbl(y) > MeanIR dilindungi ke dalam *minority bag*, sedangkan penghapusan sebesar P% dari total data latih hanya diambil dari *pool* kandidat mayoritas. Pada split Train (MeanIR = 7,71), empat kelas minoritas (Monocyte, Unknown, Basophil, Eosinophil) mengunci 845 citra (18,6%), menyisakan 3.693 citra (81,4%) sebagai *pool* kandidat hapus.

Implementasi di notebook `02b` mengikuti ide dasar tersebut (kelas minoritas dilindungi; kelas yang mencapai MeanIR dikeluarkan dari penghapusan), dengan penyesuaian penulis: kuota hapus per Film ID dan prioritas hapus citra *near-duplicate* (pHash).

Empat alasan:

1. **Termasuk nilai yang diuji literatur, sebagai batas atasnya.** Charte et al. (2015) menguji P ∈ {10%, 20%, 25%} (bagian 5.1). Penulis memilih nilai terbesar karena koreksi ketimpangan pada dataset ini terlalu kecil di P yang lebih rendah (alasan 2). Pilihan ini **bukan** mengikuti hasil paper: di sana ML-RUS 10% menjadi konfigurasi undersampling terbaik, dan peringkat ML-RUS memburuk pada 20% dan 25% di ketiga metrik (Table 2; Accuracy 2,14 → 3,02 → 3,47, makin kecil makin baik). Paper juga menyimpulkan *information loss* akibat ML-RUS membuatnya kalah dari oversampling (ML-ROS). Selain itu, eksperimen paper memakai data multilabel tabular/teks dan beberapa *classifier* klasik, bukan deteksi objek, sehingga tidak bisa dipindahkan langsung.
2. **P lebih kecil (10–20%) terlalu lemah menggeser ketimpangan.** Pada P = 10% (453 citra dihapus), rasio Neutrophil:Eosinophil hanya bergerak dari 19,5:1 ke ±17,4:1; pada P = 20% (907 citra) masih ±15,2:1. Pada P = 25% (1.134 citra dihapus) rasio turun menjadi **13,8:1** (Neutrophil:Basophil dari 16,2:1 menjadi 11,5:1) dengan sisa 3.404 citra latih (75%).
3. **P lebih besar (mis. P = 48% untuk menyamai rasio RFS) menyebabkan *information loss* berat.**
   - *Redundansi aktual sangat rendah.* Audit pHash (d ≤ 10) pada 4.538 citra Train hanya menemukan **53 salinan near-duplicate** (1,2%) di *pool* hapus. Pada P = 25%, seluruh 53 duplikat sudah terhapus lebih dulu, sehingga 1.081 citra sisanya yang dihapus adalah citra unik. Pada P = 48% (2.178 citra dihapus), lebih dari 2.100 citra unik hilang: hampir separuh data latih untuk YOLO11m (±20 juta parameter).
   - *Hilangnya hard negatives dan konteks latar.* Citra mayoritas berisi sel darah merah, variasi pewarnaan Giemsa, dan kelas non-WBC (Artifact, Others) yang berfungsi sebagai *hard negatives*. Pada P = 25% stok Artifact (805 → 606) dan Others (802 → 555) masih terjaga di kisaran 69–75%. Pada P = 48% hampir separuhnya hilang.
   - *Keutuhan antar-preparat.* Dengan kuota per Film ID, pada P = 25% seluruh 22 preparat Train mempertahankan **> 70%** citranya (preparat terkecil `95-9-1-3` menyisakan 20 dari 28 citra). Pemangkasan mendekati 50% menggerus preparat kecil terlalu tipis.
4. **Konfirmasi setelah fakta (*post-hoc*, bukan dasar pemilihan).** Pada test set, ML-RUS P = 25% sudah menunjukkan gejala *information loss*: False Positive naik 50 → 62 dan Macro-F1 turun 0,9023 → 0,8805. Ini konsisten dengan dugaan bahwa menaikkan P lebih lanjut akan memperburuk detektor.

---

## 2. Mengapa t = 0,25 pada RFS (oversampling)

RFS (Gupta et al., 2019) menghitung faktor ulang kelas dari proporsi citra yang memuat kelas c di set Train, f_c = n_citra(c) / N_train, lalu faktor ulang citra i dari kelas terlangka di dalamnya:

$$r_c = \max\!\left(1,\; \sqrt{\frac{t}{f_c}}\right), \qquad r_i = \max_{c \in i} r_c$$

Nilai t tidak bisa disalin dari paper aslinya; ia harus diturunkan dari spektrum f_c split Train.

### a. Nilai bawaan paper (t = 0,001) tidak bisa dipakai

Paper LVIS memakai t = 0,001 karena LVIS memiliki 1.203 kelas sehingga kelas langka berfrekuensi f_c < 0,001. Raabin-WBC hanya memiliki 8 kelas, dan kelas WBC paling langka (Eosinophil) memiliki f_c = 153 / 4.538 = **0,0337**. Maka

$$\sqrt{0{,}001 / 0{,}0337} = 0{,}17 < 1 \;\Rightarrow\; r_c = 1{,}00 \text{ untuk semua kelas}$$

Artinya t = 0,001 **tidak melakukan oversampling sama sekali** (identik dengan baseline). Skala t harus dikalibrasi ulang mengikuti distribusi dataset.

### b. Koridor batas bawah dan batas atas dari distribusi Train

Tiga kelas non-WBC (Artifact, Unknown, Others) dikunci pada r_c = 1,00 agar objek artefak dan sel berlabel ambigu tidak digandakan. Penyesuaian t difokuskan pada 5 kelas WBC. Hasil survei (output notebook 02a):

| Kelas WBC | n_citra | f_c | t=0,001 | t=0,05 | t=0,10 | t=0,20 | **t=0,25** | t=0,30 | t=0,40 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Neutrophil (mayoritas) | 2.518 | 0,5549 | 1,00 | 1,00 | 1,00 | 1,00 | **1,00** | 1,00 | 1,00 |
| Lymphocyte (mayoritas) | 1.196 | 0,2636 | 1,00 | 1,00 | 1,00 | 1,00 | **1,00** | 1,07 | 1,23 |
| Monocyte (minoritas) | 278 | 0,0613 | 1,00 | 1,00 | 1,28 | 1,81 | **2,02** | 2,21 | 2,56 |
| Basophil (minoritas) | 181 | 0,0399 | 1,00 | 1,12 | 1,58 | 2,24 | **2,50** | 2,74 | 3,17 |
| Eosinophil (minoritas) | 153 | 0,0337 | 1,00 | 1,22 | 1,72 | 2,44 | **2,72** | 2,98 | 3,44 |

Tabel ini menunjukkan jurang frekuensi alami antara tiga kelas WBC minoritas dan dua kelas WBC mayoritas:

- **Batas bawah (t > 0,0613).** Monocyte adalah kelas WBC minoritas dengan frekuensi tertinggi (f_c = 0,0613, IRLbl = 9,06 > MeanIR). Pada t = 0,05 Monocyte masih r_c = 1,00 sehingga tidak ikut di-*oversample*. Agar ketiga kelas minoritas terangkat, t harus melebihi 0,0613.
- **Batas atas (t ≤ 0,2636).** Lymphocyte adalah kelas mayoritas dengan frekuensi terendah (f_c = 0,2636, IRLbl = 2,11). Begitu t melewati 0,2636 (t = 0,30 dan 0,40), Lymphocyte ikut digandakan (1,07× hingga 1,23×), menyimpang dari tujuan *minority oversampling* dan membengkakkan durasi epoch.
- **Titik pilihan t = 0,25.** Nilai ini terletak tepat di bawah batas atas (0,25 < 0,2636). Intensitas penyeimbangan untuk tiga kelas minoritas dimaksimalkan (Monocyte 2,02×, Basophil 2,50×, Eosinophil 2,72×) sambil menjaga:
  1. Neutrophil dan Lymphocyte tetap terkunci di r_c = 1,00.
  2. Faktor ulang tertinggi (Eosinophil 2,72×) masih di bawah 3×, sehingga risiko *memorization*/overfitting terhadap 153 citra Eosinophil terkendali (dibantu augmentasi *online* Mosaic, HSV, dan geometri bawaan YOLO di tiap epoch).
  3. Efek ko-okurensi pada Neutrophil minimal: kelas ini hanya tumbuh 1,07× (3.103 → 3.331 instance).

Dampak akhir pada split Train: 4.538 citra unik menjadi 5.361 baris manifest (1,18×); rasio Neutrophil:Eosinophil 19,5× → 7,6×.

---

## 3. Keselarasan metodologis ML-RUS (P = 25%) dan RFS (t = 0,25)

Penguji dapat bertanya mengapa t digeser jauh dari angka paper (0,001 → 0,25) sementara P dipertahankan di 25% alih-alih didorong ke 48%. Jawabannya terletak pada sifat matematis kedua parameter:

| Dimensi | P pada ML-RUS | t pada RFS |
|:---|:---|:---|
| Skala parameter | Tidak bergantung pada jumlah kelas (0–100% data latih yang dihapus) | Bergantung pada jumlah kelas; harus diskalakan ulang mengikuti f_c dataset |
| Efek nilai pada dataset ini | P = 25% sudah aktif: 1.134 citra dihapus, rasio 19,5:1 → 13,8:1 | t = 0,001 tidak berefek (r_c = 1,00 untuk semua kelas) |
| Biaya menaikkan parameter | Membuang informasi visual unik secara permanen (duplikat hanya 53 citra) dan memangkas *hard negatives* | Tidak membuang citra asli; konteks RBC dan 22 Film ID tetap utuh |
| Prinsip kesetaraan | Diuji pada zona operasional terkuat yang masih menjaga variasi preparat (> 70% per film) dan *hard negatives* | Diuji pada zona operasional terkuat di dalam jurang frekuensi alami tanpa menggandakan kelas mayoritas |

Dengan demikian perbandingan ML-RUS (P = 25%) dan RFS (t = 0,25) dimaksudkan sebagai perbandingan pada konfigurasi terkuat yang sahih bagi karakteristik Raabin-WBC (4.538 citra Train, 8 kelas, redundansi ±1,2%).

> **Keterbatasan yang perlu dinyatakan di naskah.** Konfigurasi ini menghasilkan penurunan ketimpangan yang tidak setara: rasio Neutrophil:Eosinophil menjadi 7,6× pada RFS dan 13,8× pada ML-RUS. Sel *legacy* di notebook `02b` (sweep P) menunjukkan P = 48% diperlukan untuk menyamai rasio RFS pada t = 0,2. Perbedaan hasil antar-arm sebagian dapat berasal dari perbedaan intensitas penyeimbangan ini, bukan hanya dari jenis tekniknya.
