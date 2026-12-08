# Seleksi Citra Blur & Penyeimbangan Dataset Penyakit Daun Padi

Pipeline Python (**Pengolahan Citra Digital — Semester 7**) untuk memisahkan citra daun padi yang **blur / tidak jelas / rusak / duplikat** serta memastikan jumlah data **Berpenyakit vs Sehat** di **seluruh 5 kelas penyakit** tepat **seimbang 1:1**.

## Struktur Direktori

```text
seleksi-dataset-daun-padi/
├── seleksi_dataset.py        # Skrip utama seleksi blur & penyeimbangan 1:1 (di luar folder dataset)
├── requirements.txt
├── sebelum_seleksi/          # Data mentah gabungan (termasuk foto blur & duplikat)
│   ├── Bercak/
│   │   ├── Berpenyakit/
│   │   └── Sehat/
│   ├── Blas/
│   │   ├── Berpenyakit/
│   │   └── Sehat/
│   ├── Hawar Daun/
│   │   ├── Berpenyakit/
│   │   └── Sehat/
│   ├── Hawar Pelepah/
│   │   ├── Berpenyakit/
│   │   └── Sehat/
│   └── Tungro/
│       ├── Berpenyakit/
│       └── Sehat/
├── hasil_seleksi/            # Data bersih hasil seleksi blur & seimbang 1:1 per kelas
│   └── <5 Kelas Penyakit>/<Berpenyakit (N) & Sehat (N)>
└── laporan_seleksi/          # Grafik perbandingan, CSV audit, JSON, & sampel visual
```

## Cara Menjalankan

```bash
pip install -r requirements.txt
python seleksi_dataset.py
```

*(Laporan angka lengkap, grafik sebelum-sesudah, serta folder `sebelum_seleksi/` & `hasil_seleksi/` sedang diproses dan akan segera diperbarui ke repositori ini.)*
