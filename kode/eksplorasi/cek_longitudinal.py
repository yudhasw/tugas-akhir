"""
cek_longitudinal.py  (versi tanpa pandas, hanya pustaka bawaan Python)
======================================================================
Menghitung jumlah subjek MCI di ADNI yang layak untuk penelitian
prediksi konversi MCI -> Alzheimer dengan MRI longitudinal
(scan baseline + scan kedua).

Definisi:
  - Subjek MCI   : DX_bl = EMCI atau LMCI.
  - Punya MRI    : kunjungan memiliki hasil FreeSurfer di ADNIMERGE
                   (Hippocampus / WholeBrain / Ventricles tidak kosong).
                   Ini PERKIRAAN. Untuk hasil lebih akurat, berikan CSV
                   Advanced Search IDA dengan opsi --mri.
  - Scan kedua   : kunjungan bulan ke-S (diuji S = 6, 12, 24).
  - pMCI         : diagnosis Dementia pertama muncul SETELAH bulan S
                   dan paling lambat bulan H (jendela prediksi).
  - sMCI         : tidak pernah Dementia sampai bulan H dan punya
                   kunjungan pada/sesudah bulan H.

Cara pakai (tidak perlu pip install apa pun):
    python cek_longitudinal.py --adnimerge ADNIMERGE.csv
    python cek_longitudinal.py --adnimerge ADNIMERGE.csv --mri idaSearch.csv

Hasil hanya angka agregat, disimpan ke ringkasan_longitudinal.txt.
"""

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

SCAN_KEDUA = [6, 12, 24]
JENDELA = [24, 36, 48]
KOLOM_MRI = ["HIPPOCAMPUS", "WHOLEBRAIN", "VENTRICLES"]
WINDOW_MRI_HARI = 90

_log = []


def tulis(t=""):
    print(t)
    _log.append(str(t))


def kosong(v):
    return v is None or str(v).strip() in ("", "NA", "nan", "NaN", "-4", "-1")


def ke_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def ke_tanggal(v):
    v = (v or "").strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(v[:10] if fmt.startswith("%Y") else v, fmt)
        except ValueError:
            continue
    return None


def baca_csv(path):
    try:
        f = open(path, newline="", encoding="utf-8-sig")
    except FileNotFoundError:
        sys.exit(f"File tidak ditemukan: {path}")
    with f:
        rd = csv.DictReader(f)
        rows = [{(k or "").strip().upper(): v for k, v in r.items()} for r in rd]
    return rows


def muat_adnimerge(path):
    rows = baca_csv(path)
    if not rows:
        sys.exit("ADNIMERGE kosong atau tidak terbaca.")
    wajib = ["RID", "PTID", "VISCODE", "DX_BL", "DX", "EXAMDATE"]
    kurang = [c for c in wajib if c not in rows[0]]
    if kurang:
        sys.exit(f"Kolom wajib tidak ada di ADNIMERGE: {kurang}")
    kol_mri = [c for c in KOLOM_MRI if c in rows[0]]
    for r in rows:
        b = ke_float(r.get("M")) if "M" in r else None
        if b is None:
            vc = (r["VISCODE"] or "").lower()
            m = re.match(r"m(\d+)", vc)
            b = 0.0 if vc == "bl" else (float(m.group(1)) if m else None)
        r["_BULAN"] = b
        r["_TGL"] = ke_tanggal(r["EXAMDATE"])
        r["_DEM"] = "dementia" in (r["DX"] or "").lower()
        r["_MRI"] = any(not kosong(r.get(c)) for c in kol_mri)
    return rows


def pakai_mri_ida(rows, path):
    ida = baca_csv(path)
    if not ida:
        tulis("CSV MRI kosong; memakai perkiraan FreeSurfer.")
        return
    k_sub = next((k for k in ida[0] if k in ("SUBJECT", "SUBJECT ID", "PTID")), None)
    k_tgl = next((k for k in ida[0] if k in ("ACQ DATE", "ACQUISITION DATE", "SCAN DATE")), None)
    if not k_sub or not k_tgl:
        tulis(f"CSV MRI tidak punya kolom Subject / Acq Date (kolom: {list(ida[0])[:10]}); "
              "memakai perkiraan FreeSurfer.")
        return
    scan = defaultdict(list)
    for r in ida:
        t = ke_tanggal(r[k_tgl])
        if t:
            scan[(r[k_sub] or "").strip()].append(t)
    for r in rows:
        t = r["_TGL"]
        daftar = scan.get((r["PTID"] or "").strip(), [])
        r["_MRI"] = bool(t) and any(abs((s - t).days) <= WINDOW_MRI_HARI for s in daftar)
    tulis(f"Ketersediaan MRI diambil dari CSV IDA ({sum(len(v) for v in scan.values())} scan, "
          f"<= {WINDOW_MRI_HARI} hari dari tanggal kunjungan).")


def kelompokkan(rows, protokol=None):
    per_subjek = defaultdict(list)
    for r in rows:
        if r["DX_BL"] not in ("EMCI", "LMCI"):
            continue
        if protokol and r.get("ORIGPROT") not in protokol:
            continue
        per_subjek[r["RID"]].append(r)
    return per_subjek


def hitung(per_subjek, s, h):
    hasil = Counter()
    for _, g in per_subjek.items():
        bl = [r for r in g if r["_BULAN"] == 0]
        v2 = [r for r in g if r["_BULAN"] == s]
        if not bl or not v2 or not any(r["_MRI"] for r in bl) or not any(r["_MRI"] for r in v2):
            hasil["tanpa_2_MRI"] += 1
            continue
        dem = [r["_BULAN"] for r in g if r["_DEM"] and r["_BULAN"] is not None]
        pertama = min(dem) if dem else None
        if pertama is not None and pertama <= s:
            hasil["konversi_sebelum_scan2"] += 1
        elif pertama is not None and pertama <= h:
            hasil["pMCI"] += 1
        elif any(r["_BULAN"] is not None and r["_BULAN"] >= h for r in g):
            hasil["sMCI"] += 1
        else:
            hasil["followup_kurang"] += 1
    return hasil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adnimerge", required=True)
    ap.add_argument("--mri", help="CSV Advanced Search IDA (opsional)")
    a = ap.parse_args()

    rows = muat_adnimerge(a.adnimerge)
    if a.mri:
        pakai_mri_ida(rows, a.mri)
    else:
        tulis("Ketersediaan MRI diperkirakan dari kolom FreeSurfer di ADNIMERGE.")

    mci_rid = {r["RID"] for r in rows if r["DX_BL"] in ("EMCI", "LMCI")}
    tulis(f"Total subjek MCI baseline (EMCI + LMCI), semua fase: {len(mci_rid)}")
    ada_prot = "ORIGPROT" in rows[0]
    if ada_prot:
        per_fase = Counter()
        sudah = set()
        for r in rows:
            if r["RID"] in mci_rid and r["RID"] not in sudah:
                per_fase[r.get("ORIGPROT")] += 1
                sudah.add(r["RID"])
        tulis("Per fase pendaftaran (ORIGPROT): " +
              ", ".join(f"{k}={v}" for k, v in sorted(per_fase.items(), key=lambda x: str(x[0]))))

    kelompok = [("SEMUA FASE", None)]
    if ada_prot:
        kelompok.append(("ADNI2 + ADNI3", {"ADNI2", "ADNI3"}))
    for nama, prot in kelompok:
        per_subjek = kelompokkan(rows, prot)
        tulis("\n" + "=" * 78)
        tulis(nama)
        tulis("=" * 78)
        tulis(f"{'scan ke-2':>10} {'jendela':>8} {'pMCI':>6} {'sMCI':>6} {'total':>6} "
              f"{'tanpa 2 MRI':>12} {'konversi<=scan2':>16} {'follow-up kurang':>17}")
        for s in SCAN_KEDUA:
            for h in JENDELA:
                if h <= s:
                    continue
                r = hitung(per_subjek, s, h)
                tulis(f"{'bln '+str(s):>10} {str(h)+' bln':>8} {r['pMCI']:>6} {r['sMCI']:>6} "
                      f"{r['pMCI']+r['sMCI']:>6} {r['tanpa_2_MRI']:>12} "
                      f"{r['konversi_sebelum_scan2']:>16} {r['followup_kurang']:>17}")

    tulis("\nCatatan: pilihan utama rencana penelitian = scan ke-2 bulan 12, jendela 36 bulan.")
    with open("ringkasan_longitudinal.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(_log))
    print("\nRingkasan disimpan ke ringkasan_longitudinal.txt")


if __name__ == "__main__":
    main()
