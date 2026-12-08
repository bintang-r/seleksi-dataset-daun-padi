# Seleksi Citra Blur & Penyeimbangan Dataset Penyakit Daun Padi

Pipeline Python (**Pengolahan Citra Digital — Semester 7**) untuk mengkurasi dataset penyakit daun padi dari berbagai sumber (Lokal, Kaggle, dan GitHub), memisahkan citra yang **blur / tidak jelas / rusak / duplikat**, serta menyediakan pasangan kelas **Berpenyakit vs Sehat** pada setiap kelas penyakit dengan opsi penyeimbangan otomatis.

---

## Ringkasan Hasil Seleksi (Sebelum vs Sesudah)

Dari total **44.846 citra mentah** (gabungan 9 sumber lokal, Kaggle, dan GitHub), seleksi otomatis memisahkan **9.328 citra blur/tidak jelas**, **16.897 duplikat (MD5 + dHash)**, **3.388 pencahayaan/kontras buruk**, **8 resolusi kecil**, dan **1 file korup** sehingga tersisa **15.224 citra bersih unik**. Pada mode default (`--mode seimbang`), dihasilkan **8.210 citra final** yang 100% tajam, unik, dan tepat seimbang **1:1** di seluruh 5 kelas penyakit:

| Kelas Penyakit | Sebelum (Berpenyakit) | Sebelum (Sehat) | Dihapus Blur | Lolos Kualitas (Berpenyakit / Sehat) | Sesudah Final (Berpenyakit) | Sesudah Final (Sehat) | Total Final |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Bercak** (*Brown Spot*) | 6.382 | 1.958 | 2.769 | 1.685 / 1.020 | **821** | **821** | **1.642** |
| **Blas** (*Leaf Blast*) | 12.662 | 1.958 | 2.605 | 4.198 / 880 | **821** | **821** | **1.642** |
| **Hawar Daun** (*Bacterial Leaf Blight*) | 6.398 | 1.957 | 1.737 | 1.817 / 795 | **821** | **821** | **1.642** |
| **Hawar Pelepah** (*Sheath Blight*) | 3.765 | 1.957 | 417 | 1.264 / 712 | **821** | **821** | **1.642** |
| **Tungro** (*Tungro Virus*) | 5.852 | 1.957 | 1.800 | 2.154 / 699 | **821** | **821** | **1.642** |
| **TOTAL** | **35.059** | **9.787** | **9.328** | **11.118 / 4.106** | **4.105** | **4.105** | **8.210** |

> Lihat laporan teks lengkap pada [`laporan_total_sebelum_sesudah.txt`](laporan_total_sebelum_sesudah.txt) serta audit seluruh 44.846 citra pada [`laporan_seleksi/detail_audit_semua_foto.csv`](laporan_seleksi/detail_audit_semua_foto.csv).

---

## Visualisasi Sebelum vs Sesudah Seleksi

### 1. Perbandingan Jumlah Data Sebelum vs Sesudah per Kelas
![Sebelum vs Sesudah](laporan_seleksi/grafik_01_sebelum_vs_sesudah.png)

### 2. Perbandingan Jumlah Berpenyakit vs Sehat (Seimbang 1:1)
![Sehat vs Berpenyakit](laporan_seleksi/grafik_02_perbandingan_sehat_vs_berpenyakit.png)

### 3. Distribusi Ketajaman Citra (Variance of Laplacian & Tenengrad Sobel)
![Distribusi Ketajaman](laporan_seleksi/grafik_03_distribusi_ketajaman_blur.png)

### 4. Rincian Alasan Penghapusan Citra Tidak Layak
![Alasan Penghapusan](laporan_seleksi/grafik_04_alasan_penghapusan.png)

### 5. Sampel Visual Citra BLUR / Tidak Jelas yang Dipisahkan & Dihapus
![Sampel Blur Dihapus](laporan_seleksi/sampel_01_sebelum_blur_dihapus.png)

### 6. Sampel Visual Citra Tajam Hasil Seleksi (Berpenyakit vs Sehat)
![Sampel Hasil Seleksi](laporan_seleksi/sampel_02_sesudah_sehat_vs_berpenyakit.png)

---

## Sumber Dataset Gabungan (44.846 Citra Mentah)

| Sumber Dataset | Platform | Berpenyakit | Sehat | Total |
| :--- | :--- | ---: | ---: | ---: |
| `chaitanyakamble69/rice-leaf-disease-riceguard-19k-cleaned` | Kaggle | 7.169 | 4.614 | 11.783 |
| `ai-agriculture-circuits-and-systems/rice_leaf_disease_classification` | GitHub | 5.096 | 1.306 | 6.402 |
| `imbikramsaha/paddy-doctor` | Kaggle | 4.270 | 1.764 | 6.034 |
| `nirmalsankalana/rice-leaf-disease-image` | Kaggle | 5.932 | 0 | 5.932 |
| `dataset_penyakit_daun_padi` (Dataset Awal) | Lokal | 5.000 | 0 | 5.000 |
| `shivas86/rice-leaf-disease-dataset` | Kaggle | 3.650 | 1.012 | 4.662 |
| `anshulm257/rice-disease-dataset` | Kaggle | 2.548 | 653 | 3.201 |
| `dedeikhsandwisaputra/rice-leafs-disease-dataset` | Kaggle | 1.314 | 438 | 1.752 |
| `rice_leaf_diseases` (UCI) | Lokal | 80 | 0 | 80 |
| **Total Gabungan Mentah** | **9 Sumber** | **35.059** | **9.787** | **44.846** |

---

## Struktur Direktori

```text
seleksi-dataset-daun-padi/
├── seleksi_dataset.py                 # Skrip Python utama (di luar folder dataset)
├── laporan_total_sebelum_sesudah.txt  # Laporan TXT total data sebelum & sesudah per kelas
├── requirements.txt
├── sebelum_seleksi/                   # Folder citra sebelum seleksi (di GitHub: 1.000 sampel representatif blur+tajam; lokal: penuh 44.846)
│   ├── Bercak/{Berpenyakit, Sehat}
│   ├── Blas/{Berpenyakit, Sehat}
│   ├── Hawar Daun/{Berpenyakit, Sehat}
│   ├── Hawar Pelepah/{Berpenyakit, Sehat}
│   └── Tungro/{Berpenyakit, Sehat}
├── hasil_seleksi/                     # Dataset FINAL bersih & seimbang 1:1 penuh (8.210 citra tajam unik)
│   ├── Bercak/{Berpenyakit (821), Sehat (821)}
│   ├── Blas/{Berpenyakit (821), Sehat (821)}
│   ├── Hawar Daun/{Berpenyakit (821), Sehat (821)}
│   ├── Hawar Pelepah/{Berpenyakit (821), Sehat (821)}
│   └── Tungro/{Berpenyakit (821), Sehat (821)}
└── laporan_seleksi/                   # CSV audit lengkap, JSON, TXT, & 6 grafik/contact-sheet PNG
```

> **Catatan ukuran GitHub:** Folder `hasil_seleksi/` berisi **seluruh 8.210 citra final penuh** (~260 MB). Folder `sebelum_seleksi/` pada repositori ini berisi **1.000 citra representatif** (100 citra/subfolder: campuran 50 citra blur/ditolak + 50 citra tajam) agar ukuran repo tetap di bawah batas aman GitHub (<1 GB), sedangkan arsip mentah penuh 44.846 citra (7,19 GB) tersimpan lokal dan seluruh rekam auditnya tercatat lengkap di `laporan_seleksi/detail_audit_semua_foto.csv`.

---

## Cara Menjalankan Skrip Python

```bash
pip install -r requirements.txt

# 1. Mode Seimbang Total 1:1 (default — semua 5 kelas & Sehat/Berpenyakit jumlahnya sama persis)
python seleksi_dataset.py --mode seimbang

# 2. Mode Seimbang 1:1 per Kelas (Berpenyakit == Sehat di dalam tiap kelas, antar kelas boleh beda)
python seleksi_dataset.py --mode seimbang-per-kelas

# 3. Mode Tanpa Penyeimbangan (simpan SEMUA citra bersih yang lolos filter blur & duplikat)
python seleksi_dataset.py --mode semua

# 4. Mode Interaktif (pilih langsung di terminal)
python seleksi_dataset.py --interactive
```

### Parameter Filter Ketajaman (Bisa Dikustomisasi)
- `--lap-threshold 90.0` — Ambang minimum **Variance of Laplacian** (skala 256×256)
- `--tenengrad-threshold 300.0` — Ambang minimum **Tenengrad Sobel Gradient Energy**
- `--min-dim 128` — Resolusi sisi terpendek minimum (piksel)
- `--dhash-hamming 2` — Ambang Hamming distance 64-bit Perceptual dHash (anti-duplikat visual)
- `--resize-max 384` — Standarisasi sisi terpanjang JPEG output (isi `0` untuk mempertahankan resolusi asli)
