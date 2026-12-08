"""
=============================================================================
SELEKSI CITRA BLUR / TIDAK JELAS & PENYEIMBANGAN DATASET DAUN PADI
=============================================================================
Struktur direktori kerja (skrip berada DI LUAR folder dataset):

  ./
  ├── seleksi_dataset.py          <- Skrip ini (di luar folder dataset)
  ├── requirements.txt
  ├── sebelum_seleksi/            <- Input: data mentah (termasuk blur/duplikat)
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
  ├── hasil_seleksi/              <- Output: data bersih, tajam, & SEIMBANG 1:1
  │   └── <5 Kelas Penyakit>/<Berpenyakit (N) & Sehat (N)>
  └── laporan_seleksi/            <- Grafik, CSV audit, JSON, & sampel visual

Tahapan Seleksi Otomatis:
  1. Cek integritas file (hapus citra korup / gagal baca)
  2. Cek resolusi minimum & rasio aspek (hapus gambar terlalu kecil / gepeng)
  3. Cek pencahayaan & kontras (hapus gambar terlalu gelap, silau, atau polos)
  4. Deteksi BLUR / TIDAK JELAS (skala ternormalisasi 256x256):
     - Variance of Laplacian (ketajaman frekuensi tinggi / tepi)
     - Tenengrad Gradient Energy (energi gradien Sobel Gx^2 + Gy^2)
  5. Deduplikasi global eksak (MD5) & near-duplicate visual (64-bit dHash)
  6. Penyeimbangan KETAT (Strict Equal Balancing):
     Setiap kelas penyakit memiliki jumlah foto Berpenyakit == Sehat == N,
     dan nilai N IDENTIK di seluruh 5 kelas (terverifikasi assertion).

Mata Kuliah : Pengolahan Citra Digital (Semester 7)
Author      : Muhammad Bintang R. (@bintang-r)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.ndimage import convolve

# =============================================================================
# KONFIGURASI KELAS & KERNEL PENGOLAHAN CITRA
# =============================================================================
DISEASE_CLASSES = [
    "Bercak",
    "Blas",
    "Hawar Daun",
    "Hawar Pelepah",
    "Tungro",
]
SUB_CATEGORIES = ["Berpenyakit", "Sehat"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

LAPLACIAN_KERNEL = np.array(
    [[0.0, 1.0, 0.0],
     [1.0, -4.0, 1.0],
     [0.0, 1.0, 0.0]],
    dtype=np.float32,
)
SOBEL_X = np.array(
    [[-1.0, 0.0, 1.0],
     [-2.0, 0.0, 2.0],
     [-1.0, 0.0, 1.0]],
    dtype=np.float32,
)
SOBEL_Y = np.array(
    [[-1.0, -2.0, -1.0],
     [0.0, 0.0, 0.0],
     [1.0, 2.0, 1.0]],
    dtype=np.float32,
)


@dataclass
class ImageAudit:
    filepath: str
    filename: str
    kelas: str           # Bercak, Blas, Hawar Daun, Hawar Pelepah, Tungro (asal di sebelum_seleksi)
    kategori: str        # Berpenyakit atau Sehat
    source: str
    kelas_final: str = ""  # Kelas tujuan akhir di hasil_seleksi (terisi jika TERPILIH_FINAL)
    width: int = 0
    height: int = 0
    file_size_kb: float = 0.0
    md5: str = ""
    dhash: int = 0
    laplacian_var: float = 0.0
    tenengrad: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    quality_score: float = 0.0
    status: str = "PENDING"
    reject_reason: str = ""


def detect_source_tag(filename: str) -> str:
    lower = filename.lower()
    if lower.startswith("local_utama_"):
        return "Lokal (dataset_penyakit_daun_padi)"
    if lower.startswith("local_uci_"):
        return "Lokal (UCI rice_leaf_diseases)"
    if lower.startswith("kaggle_paddydoctor_"):
        return "Kaggle: imbikramsaha/paddy-doctor"
    if lower.startswith("kaggle_anshul_"):
        return "Kaggle: anshulm257/rice-disease-dataset"
    if lower.startswith("kaggle_riceguard_"):
        return "Kaggle: chaitanyakamble69/riceguard-19k"
    if lower.startswith("kaggle_shivas_"):
        return "Kaggle: shivas86/rice-leaf-disease-dataset"
    if lower.startswith("kaggle_dedeikhsan_"):
        return "Kaggle: dedeikhsandwisaputra/rice-leafs"
    if lower.startswith("kaggle_nirmal_"):
        return "Kaggle: nirmalsankalana/rice-leaf-disease"
    if lower.startswith("github_aiagri_"):
        return "GitHub: ai-agriculture/rice_leaf_disease"
    return "Lainnya"


def compute_dhash(gray_pil: Image.Image, hash_size: int = 8) -> int:
    """Hitung 64-bit Perceptual Difference Hash (dHash) untuk deteksi near-duplicate."""
    small = gray_pil.resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def evaluate_single_image(args: Tuple[str, str, str, int]) -> ImageAudit:
    """Evaluasi kualitas 1 citra secara paralel."""
    filepath_str, kelas, kategori, eval_size = args
    path = Path(filepath_str)
    fname = path.name
    rec = ImageAudit(
        filepath=filepath_str,
        filename=fname,
        kelas=kelas,
        kategori=kategori,
        source=detect_source_tag(fname),
    )

    try:
        raw_bytes = path.read_bytes()
        rec.file_size_kb = round(len(raw_bytes) / 1024.0, 2)
        rec.md5 = hashlib.md5(raw_bytes).hexdigest()
    except Exception as e:
        rec.status = "HAPUS_RUSAK"
        rec.reject_reason = f"Gagal baca file: {e}"
        return rec

    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            img.load()
            w, h = img.size
            rec.width = w
            rec.height = h
            gray = img.convert("L")
            rec.dhash = compute_dhash(gray, hash_size=8)

            # Normalisasi ukuran ke eval_size x eval_size agar metrik blur adil lintas resolusi
            gray_norm = gray.resize((eval_size, eval_size), Image.Resampling.BILINEAR)
            arr = np.asarray(gray_norm, dtype=np.float32)

            rec.brightness = float(np.mean(arr))
            rec.contrast = float(np.std(arr))

            lap = convolve(arr, LAPLACIAN_KERNEL, mode="reflect")
            rec.laplacian_var = float(np.var(lap))

            gx = convolve(arr, SOBEL_X, mode="reflect")
            gy = convolve(arr, SOBEL_Y, mode="reflect")
            rec.tenengrad = float(np.mean(gx * gx + gy * gy))

            res_bonus = min(math.log2(max(min(w, h), 1) / 128.0 + 1.0), 3.0)
            rec.quality_score = (
                0.50 * math.log1p(max(rec.laplacian_var, 0.0))
                + 0.35 * math.log1p(max(rec.tenengrad, 0.0))
                + 0.15 * res_bonus
            )
    except Exception as e:
        rec.status = "HAPUS_RUSAK"
        rec.reject_reason = f"Citra korup/tidak valid: {e}"
        return rec

    return rec


def filter_and_deduplicate(
    records: List[ImageAudit],
    min_dim: int,
    max_aspect: float,
    lap_threshold: float,
    tenengrad_threshold: float,
    min_brightness: float,
    max_brightness: float,
    min_contrast: float,
    dhash_hamming_thresh: int,
) -> List[ImageAudit]:
    """
    Filter berurutan:
      1. File rusak
      2. Resolusi terlalu kecil / rasio aspek ekstrem
      3. Pencahayaan terlalu gelap/silau atau kontras datar
      4. BLUR / TIDAK JELAS (Laplacian Variance & Tenengrad)
      5. Duplikat eksak (MD5) & near-duplicate visual (dHash) secara global per kategori
    """
    for r in records:
        if r.status == "HAPUS_RUSAK":
            continue
        short_side = min(r.width, r.height)
        long_side = max(r.width, r.height)
        aspect = long_side / max(short_side, 1)

        if short_side < min_dim or aspect > max_aspect:
            r.status = "HAPUS_RESOLUSI_KECIL"
            r.reject_reason = f"Resolusi/aspek tidak layak ({r.width}x{r.height}, rasio={aspect:.2f})"
            continue

        if r.brightness < min_brightness or r.brightness > max_brightness or r.contrast < min_contrast:
            r.status = "HAPUS_GELAP_TERANG"
            r.reject_reason = f"Pencahayaan/kontras buruk (bright={r.brightness:.1f}, std={r.contrast:.1f})"
            continue

        if r.laplacian_var < lap_threshold or r.tenengrad < tenengrad_threshold:
            r.status = "HAPUS_BLUR"
            r.reject_reason = f"Blur/tidak jelas (lap={r.laplacian_var:.1f}, ten={r.tenengrad:.1f})"
            continue

        r.status = "LOLOS_KUALITAS"

    # Urutkan kandidat lolos dari ketajaman tertinggi -> terendah agar salinan terbaik yang disimpan
    candidates = [r for r in records if r.status == "LOLOS_KUALITAS"]
    candidates.sort(key=lambda x: x.quality_score, reverse=True)

    seen_md5: set[str] = set()
    # Deduplikasi dHash per (kategori="Sehat" global lintas 5 kelas, dan per kelas untuk Berpenyakit)
    buckets_by_group: Dict[str, List[Dict[int, List[int]]]] = {}

    for r in candidates:
        if r.md5 in seen_md5:
            r.status = "HAPUS_DUPLIKAT"
            r.reject_reason = "Duplikat eksak (MD5 identik)"
            continue

        group_key = "GLOBAL_SEHAT" if r.kategori == "Sehat" else f"DISEASE_{r.kelas}"
        if group_key not in buckets_by_group:
            buckets_by_group[group_key] = [{}, {}, {}, {}]

        h = r.dhash
        is_near_dup = False
        if dhash_hamming_thresh >= 0:
            bands = [(h >> (16 * b)) & 0xFFFF for b in range(4)]
            checked = set()
            for b in range(4):
                for existing_h in buckets_by_group[group_key][b].get(bands[b], []):
                    if existing_h in checked:
                        continue
                    checked.add(existing_h)
                    if (h ^ existing_h).bit_count() <= dhash_hamming_thresh:
                        is_near_dup = True
                        break
                if is_near_dup:
                    break

        if is_near_dup:
            r.status = "HAPUS_DUPLIKAT"
            r.reject_reason = f"Near-duplicate visual (dHash Hamming <= {dhash_hamming_thresh})"
            continue

        seen_md5.add(r.md5)
        for b in range(4):
            key = (h >> (16 * b)) & 0xFFFF
            buckets_by_group[group_key][b].setdefault(key, []).append(h)

    return records


def save_standardized_image(src_path: Path, dst_path: Path, max_side: int, jpeg_quality: int) -> None:
    """Simpan citra dalam format RGB JPEG bersih & seragam."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        if max_side > 0 and max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        img.save(dst_path, format="JPEG", quality=jpeg_quality, optimize=True)


def export_selected_results(
    records: List[ImageAudit],
    output_dir: Path,
    mode: str,
    max_per_class: Optional[int],
    resize_max: int,
    jpeg_quality: int,
) -> Tuple[Dict[str, Dict[str, int]], Dict[str, Dict[str, List[ImageAudit]]]]:
    """
    Ekspor citra yang lolos filter kualitas ke folder hasil_seleksi/ sesuai mode:
      - 'seimbang'           : Semua 5 kelas punya jumlah IDENTIK (N Berpenyakit == N Sehat).
      - 'seimbang-per-kelas' : Tiap kelas punya jumlah Berpenyakit == Sehat (1:1),
                               tetapi jumlah antar kelas penyakit boleh berbeda.
      - 'semua'              : Simpan seluruh citra bersih yang lolos filter tanpa pemotongan.
    """
    passed_diseased: Dict[str, List[ImageAudit]] = {c: [] for c in DISEASE_CLASSES}
    passed_healthy_by_cls: Dict[str, List[ImageAudit]] = {c: [] for c in DISEASE_CLASSES}

    for r in records:
        if r.status != "LOLOS_KUALITAS":
            continue
        if r.kategori == "Berpenyakit":
            passed_diseased[r.kelas].append(r)
        else:
            passed_healthy_by_cls[r.kelas].append(r)

    for c in DISEASE_CLASSES:
        passed_diseased[c].sort(key=lambda x: x.quality_score, reverse=True)
        passed_healthy_by_cls[c].sort(key=lambda x: x.quality_score, reverse=True)

    all_passed_healthy: List[ImageAudit] = []
    for c in DISEASE_CLASSES:
        all_passed_healthy.extend(passed_healthy_by_cls[c])
    all_passed_healthy.sort(key=lambda x: x.quality_score, reverse=True)

    cap = max_per_class if (max_per_class is not None and max_per_class > 0) else None
    selected_diseased: Dict[str, List[ImageAudit]] = {c: [] for c in DISEASE_CLASSES}
    selected_healthy: Dict[str, List[ImageAudit]] = {c: [] for c in DISEASE_CLASSES}

    if mode == "seimbang":
        min_disease = min(len(passed_diseased[c]) for c in DISEASE_CLASSES)
        max_healthy_per_cls = len(all_passed_healthy) // len(DISEASE_CLASSES)
        n_target = min(min_disease, max_healthy_per_cls)
        if cap is not None:
            n_target = min(n_target, cap)
        if n_target <= 0:
            raise RuntimeError(
                "Jumlah seimbang N=0! Periksa ambang filter atau isi folder sebelum_seleksi."
            )
        print(
            f"\n[MODE: SEIMBANG TOTAL 1:1] Min berpenyakit={min_disease:,} | "
            f"Kuota sehat unik/kelas={max_healthy_per_cls:,} -> "
            f"TARGET: N = {n_target:,} per subfolder (Total {10 * n_target:,} citra unik)",
            flush=True,
        )
        # Prioritaskan sehat dari kelasnya, lengkapi dari surplus sehat unik kelas lain
        used_h: set[str] = set()
        surplus_h: List[ImageAudit] = []
        for c in DISEASE_CLASSES:
            selected_diseased[c] = passed_diseased[c][:n_target]
            take_h = passed_healthy_by_cls[c][:n_target]
            selected_healthy[c].extend(take_h)
            for r in take_h:
                used_h.add(r.filepath)
            surplus_h.extend(passed_healthy_by_cls[c][n_target:])
        surplus_h.sort(key=lambda x: x.quality_score, reverse=True)
        idx_s = 0
        for c in DISEASE_CLASSES:
            while len(selected_healthy[c]) < n_target:
                cand = surplus_h[idx_s]
                idx_s += 1
                if cand.filepath not in used_h:
                    selected_healthy[c].append(cand)
                    used_h.add(cand.filepath)

    elif mode == "seimbang-per-kelas":
        # Tiap kelas 1:1 (Berpenyakit == Sehat), dialokasikan proporsional dari pool sehat unik
        # Mulai dari jumlah penyakit (dibatasi cap), lalu turunkan secara merata jika total > stok sehat
        targets = {
            c: (min(len(passed_diseased[c]), cap) if cap is not None else len(passed_diseased[c]))
            for c in DISEASE_CLASSES
        }
        total_h_avail = len(all_passed_healthy)
        while sum(targets.values()) > total_h_avail:
            # Kurangi kelas dengan target terbesar 1 demi 1 hingga pas dengan stok sehat unik
            max_c = max(DISEASE_CLASSES, key=lambda c: targets[c])
            targets[max_c] -= 1
        print(f"\n[MODE: SEIMBANG 1:1 PER KELAS] Target per kelas: {targets}", flush=True)
        used_h = set()
        surplus_h = []
        for c in DISEASE_CLASSES:
            t_c = targets[c]
            selected_diseased[c] = passed_diseased[c][:t_c]
            take_h = passed_healthy_by_cls[c][:t_c]
            selected_healthy[c].extend(take_h)
            for r in take_h:
                used_h.add(r.filepath)
            surplus_h.extend(passed_healthy_by_cls[c][t_c:])
        surplus_h.sort(key=lambda x: x.quality_score, reverse=True)
        idx_s = 0
        for c in DISEASE_CLASSES:
            while len(selected_healthy[c]) < targets[c]:
                cand = surplus_h[idx_s]
                idx_s += 1
                if cand.filepath not in used_h:
                    selected_healthy[c].append(cand)
                    used_h.add(cand.filepath)

    elif mode == "semua":
        print("\n[MODE: SEMUA LOLOS (TANPA PENYEIMBANGAN)] Menyimpan seluruh citra bersih yang lolos filter.", flush=True)
        for c in DISEASE_CLASSES:
            selected_diseased[c] = passed_diseased[c][:cap] if cap is not None else list(passed_diseased[c])
            selected_healthy[c] = passed_healthy_by_cls[c][:cap] if cap is not None else list(passed_healthy_by_cls[c])
    else:
        raise ValueError(f"Mode tidak dikenal: {mode}")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_map: Dict[str, Dict[str, List[ImageAudit]]] = {}
    counts_out: Dict[str, Dict[str, int]] = {}
    all_used_paths: set[str] = set()

    for cls in DISEASE_CLASSES:
        sel_dis = selected_diseased[cls]
        sel_hea = selected_healthy[cls]
        selected_map[cls] = {"Berpenyakit": sel_dis, "Sehat": sel_hea}
        counts_out[cls] = {"Berpenyakit": len(sel_dis), "Sehat": len(sel_hea)}

        for r in sel_dis:
            r.status = "TERPILIH_FINAL"
            r.kelas_final = cls
            all_used_paths.add(r.filepath)
        for r in sel_hea:
            r.status = "TERPILIH_FINAL"
            r.kelas_final = cls
            all_used_paths.add(r.filepath)

        slug = cls.lower().replace(" ", "_")
        for sub_name, items in [("Berpenyakit", sel_dis), ("Sehat", sel_hea)]:
            sub_dir = output_dir / cls / sub_name
            sub_dir.mkdir(parents=True, exist_ok=True)
            prefix = f"{slug}_berpenyakit" if sub_name == "Berpenyakit" else f"{slug}_sehat"
            for i, rec in enumerate(items, 1):
                dst = sub_dir / f"{prefix}_{i:04d}.jpg"
                save_standardized_image(Path(rec.filepath), dst, resize_max, jpeg_quality)

    for r in records:
        if r.status == "LOLOS_KUALITAS":
            r.status = "LOLOS_CADANGAN"

    # VERIFIKASI INTEGRITAS & KESEIMBANGAN SESUAI MODE
    total_exported = sum(counts_out[c]["Berpenyakit"] + counts_out[c]["Sehat"] for c in DISEASE_CLASSES)
    assert len(all_used_paths) == total_exported, "Terdeteksi file duplikat antar folder!"
    for cls in DISEASE_CLASSES:
        n_dis = len(list((output_dir / cls / "Berpenyakit").glob("*.jpg")))
        n_hea = len(list((output_dir / cls / "Sehat").glob("*.jpg")))
        assert n_dis == counts_out[cls]["Berpenyakit"]
        assert n_hea == counts_out[cls]["Sehat"]
        if mode in ("seimbang", "seimbang-per-kelas"):
            assert n_dis == n_hea, f"Gagal verifikasi 1:1 pada {cls}: {n_dis} vs {n_hea}"
    if mode == "seimbang":
        ref_n = counts_out[DISEASE_CLASSES[0]]["Berpenyakit"]
        for cls in DISEASE_CLASSES:
            assert counts_out[cls]["Berpenyakit"] == ref_n and counts_out[cls]["Sehat"] == ref_n

    print(
        f"[VERIFIED] Ekspor selesai ({mode}) — Total {total_exported:,} citra bersih unik: {counts_out}",
        flush=True,
    )
    return counts_out, selected_map


def generate_reports_and_charts(
    records: List[ImageAudit],
    selected_map: Dict[str, Dict[str, List[ImageAudit]]],
    counts_out: Dict[str, Dict[str, int]],
    mode: str,
    report_dir: Path,
    lap_threshold: float,
    tenengrad_threshold: float,
) -> Dict:
    """Hasilkan laporan CSV, JSON, 4 grafik analisis, dan 2 contact-sheet visual sebelum vs sesudah."""
    report_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(r) for r in records])

    # 1. Detail audit semua foto
    df.to_csv(report_dir / "detail_audit_semua_foto.csv", index=False, encoding="utf-8")

    # 2. Ringkasan sebelum vs sesudah per (Kelas, Kategori)
    rows = []
    for cls in DISEASE_CLASSES:
        for kat in SUB_CATEGORIES:
            sub = df[(df["kelas"] == cls) & (df["kategori"] == kat)]
            valid_sub = sub[sub["status"] != "HAPUS_RUSAK"]
            final_sub = df[(df["kelas_final"] == cls) & (df["kategori"] == kat) & (df["status"] == "TERPILIH_FINAL")]
            rows.append({
                "Kelas": cls,
                "Kategori": kat,
                "Sebelum_Seleksi": int(len(sub)),
                "Hapus_Rusak": int((sub["status"] == "HAPUS_RUSAK").sum()),
                "Hapus_Resolusi_Kecil": int((sub["status"] == "HAPUS_RESOLUSI_KECIL").sum()),
                "Hapus_Gelap_Terang": int((sub["status"] == "HAPUS_GELAP_TERANG").sum()),
                "Hapus_Blur_Tidak_Jelas": int((sub["status"] == "HAPUS_BLUR").sum()),
                "Hapus_Duplikat": int((sub["status"] == "HAPUS_DUPLIKAT").sum()),
                "Lolos_Kualitas": int(sub["status"].isin(["TERPILIH_FINAL", "LOLOS_CADANGAN"]).sum()),
                "Hasil_Seleksi_Final": int(len(final_sub)),
                "Mean_Laplacian_Sebelum": round(float(valid_sub["laplacian_var"].mean()), 2) if len(valid_sub) else 0.0,
                "Mean_Laplacian_Sesudah": round(float(final_sub["laplacian_var"].mean()), 2) if len(final_sub) else 0.0,
            })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(report_dir / "laporan_seleksi_sebelum_sesudah.csv", index=False, encoding="utf-8")

    # 3. Ringkasan perbandingan Sehat vs Berpenyakit per Kelas
    comp_rows = []
    for cls in DISEASE_CLASSES:
        sub_dis_raw = df[(df["kelas"] == cls) & (df["kategori"] == "Berpenyakit")]
        sub_hea_raw = df[(df["kelas"] == cls) & (df["kategori"] == "Sehat")]
        sub_dis_fin = df[(df["kelas_final"] == cls) & (df["kategori"] == "Berpenyakit") & (df["status"] == "TERPILIH_FINAL")]
        sub_hea_fin = df[(df["kelas_final"] == cls) & (df["kategori"] == "Sehat") & (df["status"] == "TERPILIH_FINAL")]
        n_d = int(len(sub_dis_fin))
        n_h = int(len(sub_hea_fin))
        ratio_str = "1 : 1" if n_d == n_h else f"{n_d} : {n_h}"
        comp_rows.append({
            "Kelas_Penyakit": cls,
            "Sebelum_Berpenyakit": int(len(sub_dis_raw)),
            "Sebelum_Sehat": int(len(sub_hea_raw)),
            "Dihapus_Blur_Berpenyakit": int((sub_dis_raw["status"] == "HAPUS_BLUR").sum()),
            "Dihapus_Blur_Sehat": int((sub_hea_raw["status"] == "HAPUS_BLUR").sum()),
            "Sesudah_Berpenyakit": n_d,
            "Sesudah_Sehat": n_h,
            "Selisih_Final": int(n_d - n_h),
            "Rasio_Final": ratio_str,
            "Mean_Laplacian_Berpenyakit": round(float(sub_dis_fin["laplacian_var"].mean()), 2) if n_d else 0.0,
            "Mean_Laplacian_Sehat": round(float(sub_hea_fin["laplacian_var"].mean()), 2) if n_h else 0.0,
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(report_dir / "perbandingan_sehat_vs_berpenyakit_per_kelas.csv", index=False, encoding="utf-8")

    # 4. Kontribusi per sumber dataset
    src_counts = df.groupby(["source", "kategori"]).size().unstack(fill_value=0)
    src_counts["Total"] = src_counts.sum(axis=1)
    src_counts.to_csv(report_dir / "kontribusi_per_sumber_dataset.csv", encoding="utf-8")

    tot_dis_fin = sum(counts_out[c]["Berpenyakit"] for c in DISEASE_CLASSES)
    tot_hea_fin = sum(counts_out[c]["Sehat"] for c in DISEASE_CLASSES)

    # 5. JSON ringkasan
    summary_json = {
        "mode_seleksi": mode,
        "total_sebelum_seleksi": int(len(df)),
        "total_sebelum_berpenyakit": int((df["kategori"] == "Berpenyakit").sum()),
        "total_sebelum_sehat": int((df["kategori"] == "Sehat").sum()),
        "total_dihapus_rusak": int((df["status"] == "HAPUS_RUSAK").sum()),
        "total_dihapus_resolusi_kecil": int((df["status"] == "HAPUS_RESOLUSI_KECIL").sum()),
        "total_dihapus_gelap_terang": int((df["status"] == "HAPUS_GELAP_TERANG").sum()),
        "total_dihapus_blur": int((df["status"] == "HAPUS_BLUR").sum()),
        "total_dihapus_duplikat": int((df["status"] == "HAPUS_DUPLIKAT").sum()),
        "total_lolos_kualitas": int(df["status"].isin(["TERPILIH_FINAL", "LOLOS_CADANGAN"]).sum()),
        "total_hasil_seleksi_berpenyakit": int(tot_dis_fin),
        "total_hasil_seleksi_sehat": int(tot_hea_fin),
        "total_hasil_seleksi_keseluruhan": int(tot_dis_fin + tot_hea_fin),
        "parameter_filter": {
            "laplacian_var_threshold": lap_threshold,
            "tenengrad_threshold": tenengrad_threshold,
        },
        "ringkasan_per_kelas": comp_rows,
        "detail_per_subfolder": rows,
    }
    with open(report_dir / "ringkasan_seleksi.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    # 6. File TXT ringkasan total data sebelum dan sesudah tiap kelas
    lines = [
        "==============================================================================",
        "  LAPORAN TOTAL DATA SEBELUM DAN SESUDAH SELEKSI PER KELAS (DAUN PADI)",
        "==============================================================================",
        f"Mode Seleksi            : {mode}",
        f"Ambang Blur Laplacian   : >= {lap_threshold}",
        f"Ambang Blur Tenengrad   : >= {tenengrad_threshold}",
        "",
        "------------------------------------------------------------------------------",
        "1. RINGKASAN PER KELAS PENYAKIT (BERPENYAKIT vs SEHAT)",
        "------------------------------------------------------------------------------",
        f"{'Kelas':<15} | {'Sebelum (Sakit)':>15} | {'Sebelum (Sehat)':>15} | {'Hapus Blur':>10} | {'Sesudah (Sakit)':>15} | {'Sesudah (Sehat)':>15} | {'Total Sesudah':>13}",
        "-" * 116,
    ]
    for r in comp_rows:
        cls = r["Kelas_Penyakit"]
        seb_d = r["Sebelum_Berpenyakit"]
        seb_h = r["Sebelum_Sehat"]
        blur_tot = r["Dihapus_Blur_Berpenyakit"] + r["Dihapus_Blur_Sehat"]
        ses_d = r["Sesudah_Berpenyakit"]
        ses_h = r["Sesudah_Sehat"]
        lines.append(
            f"{cls:<15} | {seb_d:>15,d} | {seb_h:>15,d} | {blur_tot:>10,d} | {ses_d:>15,d} | {ses_h:>15,d} | {ses_d + ses_h:>13,d}"
        )
    lines.extend([
        "-" * 116,
        f"{'TOTAL':<15} | {summary_json['total_sebelum_berpenyakit']:>15,d} | {summary_json['total_sebelum_sehat']:>15,d} | {summary_json['total_dihapus_blur']:>10,d} | {tot_dis_fin:>15,d} | {tot_hea_fin:>15,d} | {tot_dis_fin + tot_hea_fin:>13,d}",
        "",
        "------------------------------------------------------------------------------",
        "2. RINCIAN DETAIL PER SUBFOLDER (SEBELUM -> FILTER -> SESUDAH)",
        "------------------------------------------------------------------------------",
        f"{'Kelas':<14} | {'Kategori':<11} | {'Sebelum':>8} | {'Blur':>6} | {'Duplikat':>8} | {'Lainnya':>7} | {'Lolos':>7} | {'Final':>7} | {'Lap Seb':>8} | {'Lap Ses':>8}",
        "-" * 112,
    ])
    for r in rows:
        lain = r["Hapus_Rusak"] + r["Hapus_Resolusi_Kecil"] + r["Hapus_Gelap_Terang"]
        lines.append(
            f"{r['Kelas']:<14} | {r['Kategori']:<11} | {r['Sebelum_Seleksi']:>8,d} | {r['Hapus_Blur_Tidak_Jelas']:>6,d} | "
            f"{r['Hapus_Duplikat']:>8,d} | {lain:>7,d} | {r['Lolos_Kualitas']:>7,d} | {r['Hasil_Seleksi_Final']:>7,d} | "
            f"{r['Mean_Laplacian_Sebelum']:>8.1f} | {r['Mean_Laplacian_Sesudah']:>8.1f}"
        )
    lines.extend([
        "-" * 112,
        "",
        "------------------------------------------------------------------------------",
        "3. RINGKASAN KESELURUHAN",
        "------------------------------------------------------------------------------",
        f"Total Data Sebelum Seleksi        : {summary_json['total_sebelum_seleksi']:,} citra "
        f"({summary_json['total_sebelum_berpenyakit']:,} Berpenyakit + {summary_json['total_sebelum_sehat']:,} Sehat)",
        f"  - Dihapus (Blur / Tidak Jelas)  : {summary_json['total_dihapus_blur']:,} citra",
        f"  - Dihapus (Duplikat MD5/dHash)  : {summary_json['total_dihapus_duplikat']:,} citra",
        f"  - Dihapus (Gelap/Terang/Datar)  : {summary_json['total_dihapus_gelap_terang']:,} citra",
        f"  - Dihapus (Resolusi Kecil)      : {summary_json['total_dihapus_resolusi_kecil']:,} citra",
        f"  - Dihapus (File Korup/Rusak)    : {summary_json['total_dihapus_rusak']:,} citra",
        f"Total Lolos Filter Kualitas       : {summary_json['total_lolos_kualitas']:,} citra",
        f"Total Data Sesudah Seleksi (Final): {summary_json['total_hasil_seleksi_keseluruhan']:,} citra "
        f"({tot_dis_fin:,} Berpenyakit + {tot_hea_fin:,} Sehat)",
        "==============================================================================",
    ])
    txt_content = "\n".join(lines) + "\n"
    (report_dir / "laporan_total_sebelum_sesudah.txt").write_text(txt_content, encoding="utf-8")
    (report_dir.parent / "laporan_total_sebelum_sesudah.txt").write_text(txt_content, encoding="utf-8")

    # =========================================================================
    # VISUALISASI GRAFIK & CONTACT SHEET
    # =========================================================================
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # --- GRAFIK 1: Sebelum Seleksi vs Hasil Seleksi per Kelas ---
    fig, ax = plt.subplots(figsize=(12, 6), dpi=160)
    x = np.arange(len(DISEASE_CLASSES))
    w = 0.20
    seb_dis = [r["Sebelum_Berpenyakit"] for r in comp_rows]
    seb_hea = [r["Sebelum_Sehat"] for r in comp_rows]
    ses_dis = [r["Sesudah_Berpenyakit"] for r in comp_rows]
    ses_hea = [r["Sesudah_Sehat"] for r in comp_rows]

    b1 = ax.bar(x - 1.5 * w, seb_dis, w, label="Sebelum: Berpenyakit", color="#FCA5A5")
    b2 = ax.bar(x - 0.5 * w, seb_hea, w, label="Sebelum: Sehat", color="#86EFAC")
    b3 = ax.bar(x + 0.5 * w, ses_dis, w, label="Hasil Seleksi: Berpenyakit", color="#DC2626")
    b4 = ax.bar(x + 1.5 * w, ses_hea, w, label="Hasil Seleksi: Sehat", color="#16A34A")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{int(h):,}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_title(f"Perbandingan Jumlah Data Sebelum Seleksi vs Hasil Seleksi per Kelas (Mode: {mode})", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(DISEASE_CLASSES, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Jumlah Citra (File)", fontsize=11)
    ax.legend(frameon=True, facecolor="white", ncol=2)
    plt.tight_layout()
    plt.savefig(report_dir / "grafik_01_sebelum_vs_sesudah.png", dpi=160)
    plt.close(fig)

    # --- GRAFIK 2: Fokus Perbandingan Sehat vs Berpenyakit (Hasil Seleksi) ---
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=160)
    x2 = np.arange(len(DISEASE_CLASSES))
    w2 = 0.34
    c1 = ax.bar(x2 - w2 / 2, ses_dis, w2, label="Berpenyakit (Lolos Seleksi)", color="#EF4444")
    c2 = ax.bar(x2 + w2 / 2, ses_hea, w2, label="Sehat (Lolos Seleksi, Unik)", color="#22C55E")

    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{int(h):,}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")

    max_y = max(max(ses_dis), max(ses_hea), 1)
    ax.set_ylim(0, max_y * 1.25)
    ax.set_title(
        f"Hasil Seleksi — Perbandingan Berpenyakit vs Sehat per Kelas (Mode: {mode})\n"
        f"(Total Berpenyakit: {tot_dis_fin:,} | Total Sehat: {tot_hea_fin:,} | Grand Total: {tot_dis_fin+tot_hea_fin:,})",
        fontsize=12, fontweight="bold", pad=12,
    )
    ax.set_xticks(x2)
    ax.set_xticklabels(DISEASE_CLASSES, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Jumlah Citra Final", fontsize=11)
    ax.legend(frameon=True, facecolor="white", loc="upper right")
    plt.tight_layout()
    plt.savefig(report_dir / "grafik_02_perbandingan_sehat_vs_berpenyakit.png", dpi=160)
    plt.close(fig)

    # --- GRAFIK 3: Distribusi Ketajaman (Laplacian & Tenengrad) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    valid_df = df[df["status"] != "HAPUS_RUSAK"]
    blur_df = df[df["status"] == "HAPUS_BLUR"]
    sel_df = df[df["status"] == "TERPILIH_FINAL"]

    lap_cap = float(np.percentile(valid_df["laplacian_var"], 97))
    ten_cap = float(np.percentile(valid_df["tenengrad"], 97))

    axes[0].hist(np.clip(valid_df["laplacian_var"], 0, lap_cap), bins=50, alpha=0.45, color="#94A3B8", label="Sebelum Seleksi (Semua)")
    axes[0].hist(np.clip(blur_df["laplacian_var"], 0, lap_cap), bins=50, alpha=0.75, color="#EF4444", label="Dihapus: Blur / Tidak Jelas")
    axes[0].hist(np.clip(sel_df["laplacian_var"], 0, lap_cap), bins=50, alpha=0.65, color="#10B981", label="Hasil Seleksi (Tajam)")
    axes[0].axvline(lap_threshold, color="#111827", linestyle="--", linewidth=2, label=f"Ambang Laplacian = {lap_threshold}")
    axes[0].set_title("Distribusi Variance of Laplacian", fontweight="bold")
    axes[0].set_xlabel("Variance of Laplacian (skala 256×256)")
    axes[0].set_ylabel("Jumlah Citra")
    axes[0].legend(fontsize=8.5)

    axes[1].hist(np.clip(valid_df["tenengrad"], 0, ten_cap), bins=50, alpha=0.45, color="#94A3B8", label="Sebelum Seleksi (Semua)")
    axes[1].hist(np.clip(blur_df["tenengrad"], 0, ten_cap), bins=50, alpha=0.75, color="#EF4444", label="Dihapus: Blur / Tidak Jelas")
    axes[1].hist(np.clip(sel_df["tenengrad"], 0, ten_cap), bins=50, alpha=0.65, color="#10B981", label="Hasil Seleksi (Tajam)")
    axes[1].axvline(tenengrad_threshold, color="#111827", linestyle="--", linewidth=2, label=f"Ambang Tenengrad = {tenengrad_threshold}")
    axes[1].set_title("Distribusi Energi Gradien Tepi (Tenengrad)", fontweight="bold")
    axes[1].set_xlabel("Tenengrad Gradient Energy (skala 256×256)")
    axes[1].set_ylabel("Jumlah Citra")
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Pemisahan Citra Blur / Tidak Jelas vs Citra Tajam", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(report_dir / "grafik_03_distribusi_ketajaman_blur.png", dpi=160)
    plt.close(fig)

    # --- GRAFIK 4: Breakdown Alasan Penghapusan per Kelas ---
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=160)
    categories = [
        ("HAPUS_BLUR", "Blur / Tidak Jelas", "#EF4444"),
        ("HAPUS_DUPLIKAT", "Duplikat (MD5 & dHash)", "#F59E0B"),
        ("HAPUS_GELAP_TERANG", "Pencahayaan / Kontras Buruk", "#8B5CF6"),
        ("HAPUS_RESOLUSI_KECIL", "Resolusi Kecil / Rasio Ekstrem", "#EC4899"),
        ("HAPUS_RUSAK", "File Rusak / Korup", "#374151"),
    ]
    bottom = np.zeros(len(DISEASE_CLASSES))
    for st, lbl, col in categories:
        vals = np.array([int(((df["kelas"] == c) & (df["status"] == st)).sum()) for c in DISEASE_CLASSES])
        ax.bar(DISEASE_CLASSES, vals, bottom=bottom, label=lbl, color=col, width=0.52)
        bottom += vals

    for idx_c, tot in enumerate(bottom):
        ax.annotate(f"Total hapus:\n{int(tot):,}", xy=(idx_c, tot), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_title("Rincian Citra Tidak Layak yang Dipisahkan per Kelas", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Jumlah Citra Dihapus", fontsize=11)
    ax.legend(frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(report_dir / "grafik_04_alasan_penghapusan.png", dpi=160)
    plt.close(fig)

    # --- CONTACT SHEET 1: Contoh Citra BLUR / TIDAK JELAS yang Dihapus ---
    fig, axes = plt.subplots(len(DISEASE_CLASSES), 5, figsize=(14, 13.5), dpi=140)
    for r_idx, cls in enumerate(DISEASE_CLASSES):
        blurs = [r for r in records if r.kelas == cls and r.status == "HAPUS_BLUR"]
        blurs.sort(key=lambda x: x.laplacian_var)
        picks = [blurs[int(i)] for i in np.linspace(0, len(blurs) - 1, min(5, len(blurs)), dtype=int)] if blurs else []
        for c_idx in range(5):
            ax = axes[r_idx, c_idx]
            ax.axis("off")
            if c_idx < len(picks):
                rec = picks[c_idx]
                try:
                    with Image.open(rec.filepath) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        im.thumbnail((256, 256))
                        ax.imshow(im)
                    ax.set_title(f"{rec.kategori}\nLap:{rec.laplacian_var:.0f} | Ten:{rec.tenengrad:.0f}", fontsize=8, color="#B91C1C", fontweight="bold")
                except Exception:
                    pass
            if c_idx == 0:
                ax.text(-0.18, 0.5, cls, transform=ax.transAxes, fontsize=11, fontweight="bold", va="center", ha="right")
    fig.suptitle("SAMPEL SEBELUM SELEKSI: Citra BLUR / Tidak Jelas yang Dipisahkan & Dihapus", fontsize=14, fontweight="bold", color="#991B1B")
    plt.tight_layout(rect=[0.08, 0.01, 1, 0.96])
    plt.savefig(report_dir / "sampel_01_sebelum_blur_dihapus.png", dpi=140)
    plt.close(fig)

    # --- CONTACT SHEET 2: Contoh Citra TAJAM Hasil Seleksi (Berpenyakit vs Sehat) ---
    fig, axes = plt.subplots(len(DISEASE_CLASSES), 6, figsize=(15, 13.5), dpi=140)
    for r_idx, cls in enumerate(DISEASE_CLASSES):
        dis_list = selected_map[cls]["Berpenyakit"]
        hea_list = selected_map[cls]["Sehat"]
        dis_picks = [dis_list[int(i)] for i in np.linspace(0, len(dis_list) - 1, min(3, len(dis_list)), dtype=int)] if dis_list else []
        hea_picks = [hea_list[int(i)] for i in np.linspace(0, len(hea_list) - 1, min(3, len(hea_list)), dtype=int)] if hea_list else []
        row_items = [(x, "Berpenyakit", "#B91C1C") for x in dis_picks] + [(x, "Sehat", "#047857") for x in hea_picks]
        for c_idx in range(6):
            ax = axes[r_idx, c_idx]
            ax.axis("off")
            if c_idx < len(row_items):
                rec, tag, col = row_items[c_idx]
                try:
                    with Image.open(rec.filepath) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        im.thumbnail((256, 256))
                        ax.imshow(im)
                    ax.set_title(f"{tag}\nLap:{rec.laplacian_var:.0f} | Ten:{rec.tenengrad:.0f}", fontsize=8, color=col, fontweight="bold")
                except Exception:
                    pass
            if c_idx == 0:
                nd = counts_out[cls]["Berpenyakit"]
                nh = counts_out[cls]["Sehat"]
                ax.text(-0.20, 0.5, f"{cls}\n({nd:,} vs {nh:,})", transform=ax.transAxes,
                        fontsize=10.5, fontweight="bold", va="center", ha="right")
    fig.suptitle("SAMPEL HASIL SELEKSI: Citra Tajam & Jelas — Berpenyakit (Kiri) vs Sehat (Kanan)", fontsize=14, fontweight="bold", color="#065F46")
    plt.tight_layout(rect=[0.09, 0.01, 1, 0.96])
    plt.savefig(report_dir / "sampel_02_sesudah_sehat_vs_berpenyakit.png", dpi=140)
    plt.close(fig)

    return summary_json


def choose_mode_interactively() -> str:
    """Menu interaktif terminal bagi user untuk memilih apakah data diseimbangkan atau tidak."""
    print("\nPilih mode hasil seleksi:")
    print("  [1] Seimbang Total 1:1    -> Semua 5 kelas jumlahnya SAMA PERSIS (Berpenyakit == Sehat == N)")
    print("  [2] Seimbang per Kelas    -> Di tiap kelas Berpenyakit == Sehat (1:1), antar kelas boleh beda")
    print("  [3] Tidak Diseimbangkan  -> Simpan SEMUA citra bersih yang lolos filter blur & duplikat")
    while True:
        ans = input("Masukkan pilihan [1/2/3] (default 1): ").strip()
        if ans in ("", "1"):
            return "seimbang"
        if ans == "2":
            return "seimbang-per-kelas"
        if ans == "3":
            return "semua"
        print("Pilihan tidak valid, silakan ketik 1, 2, atau 3.")


def main():
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Seleksi Citra Blur/Tidak Jelas dari folder 'sebelum_seleksi' ke 'hasil_seleksi' dengan opsi penyeimbangan."
    )
    parser.add_argument("--input-dir", type=Path, default=base_dir / "sebelum_seleksi", help="Folder input sebelum seleksi")
    parser.add_argument("--output-dir", type=Path, default=base_dir / "hasil_seleksi", help="Folder output hasil seleksi bersih")
    parser.add_argument("--report-dir", type=Path, default=base_dir / "laporan_seleksi", help="Folder output laporan & grafik")
    parser.add_argument(
        "--mode",
        choices=["seimbang", "seimbang-per-kelas", "semua"],
        default="seimbang",
        help="Mode penyeimbangan output: 'seimbang' (default, 1:1 sama di semua kelas), 'seimbang-per-kelas' (1:1 per kelas), atau 'semua' (tanpa pemotongan)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Tampilkan menu interaktif di terminal untuk memilih mode seimbang / tidak seimbang",
    )
    parser.add_argument("--eval-size", type=int, default=256, help="Ukuran normalisasi untuk evaluasi ketajaman (default: 256)")
    parser.add_argument("--min-dim", type=int, default=128, help="Sisi terpendek minimum piksel (default: 128)")
    parser.add_argument("--max-aspect", type=float, default=4.5, help="Rasio aspek maksimum (default: 4.5)")
    parser.add_argument("--lap-threshold", type=float, default=90.0, help="Ambang minimum Variance of Laplacian (default: 90.0)")
    parser.add_argument("--tenengrad-threshold", type=float, default=300.0, help="Ambang minimum Tenengrad Sobel (default: 300.0)")
    parser.add_argument("--min-brightness", type=float, default=25.0, help="Kecerahan minimum (default: 25)")
    parser.add_argument("--max-brightness", type=float, default=235.0, help="Kecerahan maksimum (default: 235)")
    parser.add_argument("--min-contrast", type=float, default=18.0, help="Kontras minimum std dev (default: 18)")
    parser.add_argument("--dhash-hamming", type=int, default=2, help="Batas Hamming distance dHash near-duplicate (default: 2)")
    parser.add_argument("--max-per-class", type=int, default=0, help="Batas atas foto per subfolder (0 = otomatis maksimum)")
    parser.add_argument("--resize-max", type=int, default=384, help="Sisi terpanjang maksimum JPEG output (default: 384, 0 = asli)")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="Kualitas JPEG output (default: 85)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1), help="Jumlah worker paralel")
    args = parser.parse_args()

    mode = choose_mode_interactively() if args.interactive else args.mode

    t0 = time.time()
    print("=" * 74, flush=True)
    print("  SELEKSI CITRA BLUR / TIDAK JELAS & PENYEIMBANGAN DATASET DAUN PADI", flush=True)
    print("=" * 74, flush=True)
    print(f"  Mode   : {mode}", flush=True)
    print(f"  Input  : {args.input_dir}", flush=True)
    print(f"  Output : {args.output_dir}", flush=True)
    print(f"  Report : {args.report_dir}", flush=True)

    tasks: List[Tuple[str, str, str, int]] = []
    for cls in DISEASE_CLASSES:
        for kat in SUB_CATEGORIES:
            sub_dir = args.input_dir / cls / kat
            if not sub_dir.exists():
                print(f"  [WARNING] Subfolder tidak ditemukan: {sub_dir}", flush=True)
                continue
            files = sorted(f for f in sub_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
            print(f"  {cls:15s} / {kat:12s} : {len(files):5,d} citra", flush=True)
            for f in files:
                tasks.append((str(f), cls, kat, args.eval_size))

    print(f"  TOTAL SEBELUM SELEKSI          : {len(tasks):5,d} citra", flush=True)
    if not tasks:
        raise SystemExit(
            f"\n[ERROR] Tidak ada citra ditemukan di '{args.input_dir}'.\n"
            f"Pastikan folder '{args.input_dir.name}/<Kelas>/<Berpenyakit|Sehat>' sudah terisi citra terlebih dahulu."
        )
    print(f"\n[1/4] Evaluasi ketajaman (Laplacian + Tenengrad) & hash ({args.workers} workers)...", flush=True)

    records: List[ImageAudit] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(evaluate_single_image, t) for t in tasks]
        done = 0
        for fut in as_completed(futures):
            records.append(fut.result())
            done += 1
            if done % 3000 == 0 or done == len(tasks):
                print(f"      Progress: {done:,}/{len(tasks):,} ({done*100/len(tasks):.1f}%)", flush=True)

    print("\n[2/4] Memisahkan citra blur, tidak jelas, & duplikat...", flush=True)
    records = filter_and_deduplicate(
        records=records,
        min_dim=args.min_dim,
        max_aspect=args.max_aspect,
        lap_threshold=args.lap_threshold,
        tenengrad_threshold=args.tenengrad_threshold,
        min_brightness=args.min_brightness,
        max_brightness=args.max_brightness,
        min_contrast=args.min_contrast,
        dhash_hamming_thresh=args.dhash_hamming,
    )

    for cls in DISEASE_CLASSES:
        for kat in SUB_CATEGORIES:
            sub = [r for r in records if r.kelas == cls and r.kategori == kat]
            ok = sum(1 for r in sub if r.status == "LOLOS_KUALITAS")
            blur = sum(1 for r in sub if r.status == "HAPUS_BLUR")
            dup = sum(1 for r in sub if r.status == "HAPUS_DUPLIKAT")
            oth = len(sub) - ok - blur - dup
            print(f"      {cls:14s}/{kat:11s} | Awal:{len(sub):5,d} | Lolos:{ok:5,d} | Blur:{blur:4,d} | Dup:{dup:4,d} | Lain:{oth:3,d}", flush=True)

    print(f"\n[3/4] Ekspor hasil seleksi ke hasil_seleksi/ (mode='{mode}')...", flush=True)
    counts_out, selected_map = export_selected_results(
        records=records,
        output_dir=args.output_dir,
        mode=mode,
        max_per_class=args.max_per_class if args.max_per_class > 0 else None,
        resize_max=args.resize_max,
        jpeg_quality=args.jpeg_quality,
    )

    print("\n[4/4] Membuat laporan CSV/JSON & grafik sebelum vs sesudah...", flush=True)
    summary = generate_reports_and_charts(
        records=records,
        selected_map=selected_map,
        counts_out=counts_out,
        mode=mode,
        report_dir=args.report_dir,
        lap_threshold=args.lap_threshold,
        tenengrad_threshold=args.tenengrad_threshold,
    )

    elapsed = time.time() - t0
    print("\n" + "=" * 74, flush=True)
    print(f"  SELESAI dalam {elapsed:.1f} detik! (Mode: {mode})", flush=True)
    print(f"  Total Sebelum Seleksi           : {summary['total_sebelum_seleksi']:,} citra", flush=True)
    print(f"  Total Dihapus Blur/Tidak Jelas  : {summary['total_dihapus_blur']:,} citra", flush=True)
    print(f"  Total Dihapus Duplikat          : {summary['total_dihapus_duplikat']:,} citra", flush=True)
    print(f"  Total Hasil Seleksi Final       : {summary['total_hasil_seleksi_keseluruhan']:,} citra", flush=True)
    print(f"    -> Total Berpenyakit          : {summary['total_hasil_seleksi_berpenyakit']:,} citra", flush=True)
    print(f"    -> Total Sehat (Unik)         : {summary['total_hasil_seleksi_sehat']:,} citra", flush=True)
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()
