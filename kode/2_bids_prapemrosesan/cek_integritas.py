"""
cek_integritas.py
=================
Mencari scan yang rusak atau tidak lengkap SETELAH buat_bids.py, tanpa pustaka tambahan.

Yang diperiksa:
  1. Sesi yang gagal dikonversi (STATUS = gagal di hasil_konversi.csv).
  2. File DICOM terpotong: file dalam satu folder Image ID yang ukurannya jauh lebih kecil
     dari ukuran umum di folder itu (tanda zip rusak / unduhan terputus).
  3. Volume NIfTI dengan jumlah irisan lebih sedikit dari scan sejenis
     (kelompok manufacturer + deskripsi), tanda irisan hilang.

Contoh (WSL2):
  python3 -I cek_integritas.py --daftar kohort/unduhan_penuh/daftar_scan.csv \
      --raw /mnt/d/TA/data/adni_raw --bids /mnt/d/TA/data/bids

Keluaran di <bids>/code/:
  ringkasan_integritas.txt    angka agregat                   [aman dibagikan]
  image_ids_cek_ulang.txt     Image ID yang perlu diunduh ulang [RAHASIA]
  integritas_detail.csv       detail per scan                 [RAHASIA]
"""

import argparse
import csv
import gzip
import os
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

_log = []


def tulis(t=""):
    print(t)
    _log.append(str(t))


def norm_id(x):
    return re.sub(r"^I", "", str(x).strip(), flags=re.I)


def indeks_raw(raw):
    idx = {}
    for akar, dirs, files in os.walk(raw):
        nama = os.path.basename(akar)
        if re.fullmatch(r"I\d+", nama) and files:
            idx[norm_id(nama)] = Path(akar)
    return idx


def dim_nifti(path):
    """Baca dim[1..3] dari header NIfTI-1 (.nii.gz)."""
    try:
        with gzip.open(path, "rb") as f:
            h = f.read(348)
    except OSError:
        return None
    if len(h) < 348:
        return None
    for end in ("<", ">"):
        if struct.unpack(end + "i", h[:4])[0] == 348:
            d = struct.unpack(end + "8h", h[40:56])
            return tuple(d[1:4])
    return None


def main():
    ap = argparse.ArgumentParser(description="Cek DICOM terpotong dan volume tidak lengkap.")
    ap.add_argument("--daftar", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--bids", required=True)
    ap.add_argument("--ambang-ukuran", type=float, default=0.9,
                    help="file < ambang x median ukuran folder dianggap terpotong (bawaan 0,9)")
    ap.add_argument("--ambang-irisan", type=float, default=0.95,
                    help="volume dengan jumlah voxel < ambang x modus kelompoknya ditandai (bawaan 0,95)")
    a = ap.parse_args()

    bids = Path(a.bids)
    log = bids / "code" / "hasil_konversi.csv"
    if not log.exists():
        sys.exit(f"Tidak ada {log}. Jalankan buat_bids.py dulu.")
    rows = list(csv.DictReader(open(log, newline="", encoding="utf-8")))
    des = {norm_id(r["IMAGE_ID"]): r["DESKRIPSI"]
           for r in csv.DictReader(open(a.daftar, newline="", encoding="utf-8")) if r["PERAN"] == "utama"}
    idx = indeks_raw(a.raw)

    detail = []
    for r in rows:
        iid = norm_id(r["IMAGE_ID"])
        d = {"PTID": r["PTID"], "SESI": r["SESI"], "IMAGE_ID": r["IMAGE_ID"], "FASE": r["FASE"],
             "LABEL": r["LABEL"], "MANUFACTURER": r["MANUFACTURER"] or "?", "DESKRIPSI": des.get(iid, "?"),
             "STATUS": r["STATUS"], "N_DICOM": 0, "N_TERPOTONG": 0, "DIM": "", "MASALAH": [], "CATATAN": ""}
        folder = idx.get(iid)
        if folder:
            uk = [p.stat().st_size for p in folder.iterdir() if p.is_file()]
            d["N_DICOM"] = len(uk)
            if len(uk) > 1:
                m = median(uk)
                d["N_TERPOTONG"] = sum(1 for u in uk if u < a.ambang_ukuran * m)
        else:
            d["MASALAH"].append("folder DICOM tidak ada")
        if r["STATUS"] != "berhasil":
            d["MASALAH"].append("konversi gagal")
        else:
            nii = bids / r["PARTICIPANT_ID"] / r["SESI"] / "anat" / f"{r['PARTICIPANT_ID']}_{r['SESI']}_T1w.nii.gz"
            dim = dim_nifti(nii)
            d["DIM"] = "x".join(map(str, dim)) if dim else ""
            if not dim:
                d["MASALAH"].append("NIfTI tidak terbaca")
        if d["N_TERPOTONG"]:
            d["MASALAH"].append("DICOM terpotong")
        detail.append(d)

    # volume dengan voxel lebih sedikit dari modus kelompoknya
    # Irisan hilang = dua sumbu SAMA dengan salah satu ukuran umum di kelompoknya, tetapi sumbu
    # ketiga lebih pendek. Protokol berbeda (matriks lain) tidak ditandai.
    grup = defaultdict(list)
    for d in detail:
        if d["DIM"]:
            grup[(d["MANUFACTURER"], d["DESKRIPSI"], d["FASE"])].append(d)
    for g in grup.values():
        c = Counter(x["DIM"] for x in g)
        umum = [k for k, n in c.items() if n >= max(3, 0.1 * len(g))]   # ukuran protokol yang wajar
        for x in g:
            if x["DIM"] in umum:
                continue
            xd = dims(x["DIM"])
            for u in map(dims, umum):
                sama = [i for i in range(3) if xd[i] == u[i]]
                if len(sama) == 2:
                    j = ({0, 1, 2} - set(sama)).pop()
                    if xd[j] < a.ambang_irisan * u[j]:
                        x["MASALAH"].append("irisan lebih sedikit dari scan sejenis")
                        break
        for x in g:
            if c[x["DIM"]] < 3 and x["DIM"] not in umum and not x["MASALAH"]:
                x["CATATAN"] = "ukuran volume jarang (cek visual saat QC)"

    bermasalah = [d for d in detail if d["MASALAH"]]
    tulis(f"Sesi diperiksa: {len(detail)} | bermasalah: {len(bermasalah)} | "
          f"subjek terdampak: {len({d['PTID'] for d in bermasalah})}")
    jenis = Counter(m for d in bermasalah for m in d["MASALAH"])
    for k, n in jenis.most_common():
        tulis(f"  {n:4d}  {k}")
    if bermasalah:
        tulis("Per fase: " + ", ".join(f"{k}={n}" for k, n in sorted(Counter(d['FASE'] for d in bermasalah).items())))
        tulis("Per label: " + ", ".join(f"{k}={n}" for k, n in sorted(Counter(d['LABEL'] for d in bermasalah).items())))
        tulis("Per sesi: " + ", ".join(f"{k}={n}" for k, n in sorted(Counter(d['SESI'] for d in bermasalah).items())))
    jarang = sum(1 for d in detail if d["CATATAN"])
    tulis(f"Ukuran volume jarang (bukan rusak, cek saat QC visual): {jarang}")
    tulis("\nUkuran volume terbanyak per manufacturer:")
    for m in sorted({d["MANUFACTURER"] for d in detail}):
        c = Counter(d["DIM"] for d in detail if d["MANUFACTURER"] == m and d["DIM"])
        tulis(f"  {m}: " + ", ".join(f"{k} ({n})" for k, n in c.most_common(3)))

    code = bids / "code"
    ids = sorted({d["IMAGE_ID"] for d in bermasalah})
    (code / "image_ids_cek_ulang.txt").write_text(",".join(ids) + "\n", encoding="utf-8")
    with open(code / "integritas_detail.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader()
        for d in detail:
            w.writerow({**d, "MASALAH": "; ".join(d["MASALAH"])})
    tulis(f"\nImage ID untuk diunduh ulang: {len(ids)} -> {code / 'image_ids_cek_ulang.txt'}")
    (code / "ringkasan_integritas.txt").write_text("\n".join(_log) + "\n", encoding="utf-8")
    print("Hanya ringkasan_integritas.txt yang aman dibagikan.")


def dims(dim):
    try:
        return tuple(int(v) for v in dim.split("x"))
    except ValueError:
        return (0, 0, 0)


if __name__ == "__main__":
    main()
