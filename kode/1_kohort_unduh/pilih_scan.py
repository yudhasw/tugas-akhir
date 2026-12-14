"""
pilih_scan.py
=============
Memilih scan T1 yang perlu diunduh dari IDA: hanya kunjungan baseline dan
bulan 12 untuk subjek di kohort, dengan kekuatan medan yang sama untuk kedua
kunjungan (sesuai kolom MEDAN_BL di kohort.csv).

Hanya pustaka bawaan Python (Windows maupun WSL2).

Butuh CSV Advanced Search IDA yang memuat kolom:
  Image ID (atau Image Data ID), Subject ID, Study Date / Acq Date,
  Description, Imaging Protocol, dan sebaiknya Visit.

Contoh:
  python pilih_scan.py --kohort kohort/kohort.csv --ida "C:\\ta\\ida\\idaSearch*.csv"
  python pilih_scan.py --kohort kohort/kohort.csv --ida "idaSearch*.csv" --tanpa-repeat

Keluaran (folder kohort/unduhan_penuh/):
  image_ids_01.txt, ...     Image ID dipisah koma (maks. 100 per file)   [RAHASIA]
  daftar_scan.csv           scan terpilih per subjek dan kunjungan       [RAHASIA]
  ringkasan_pilih_scan.txt  angka agregat + nama Visit di IDA            [aman dibagikan]
"""

import argparse
import csv
import glob
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

WINDOW_HARI = 90
MB_PER_SCAN = 11.1   # dari collection uji coba: 105 scan = 1,17 GB
POLA_T1 = re.compile(r"mp.?rage|ir.?f?spgr|spgr", re.I)
POLA_BUANG = re.compile(r"localizer|calibration|scout|3-plane|survey", re.I)
POLA_REPEAT = re.compile(r"repeat|rpt", re.I)

_log = []


def tulis(t=""):
    print(t)
    _log.append(str(t))


def ke_tanggal(v):
    v = (v or "").strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(v[:10] if fmt.startswith("%Y") else v.split(" ")[0], fmt)
        except ValueError:
            continue
    return None


def baca_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip().upper(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def medan(teks):
    m = re.search(r"field\s*strength\s*=\s*([\d.]+)", teks or "", re.I)
    v = m.group(1) if m else (teks or "")
    if "1.5" in v:
        return "1.5T"
    if re.search(r"\b3(\.0)?\b", v):
        return "3T"
    return "?"


def kolom(baris, *calon, wajib=True):
    for c in calon:
        if c in baris:
            return c
    if wajib:
        sys.exit(f"Kolom {calon[0]} tidak ada di CSV IDA. Kolom yang ada: {', '.join(baris)}\n"
                 "Ulangi Advanced Search dan centang kolom tersebut di 'Display in result'.")
    return None


def main():
    ap = argparse.ArgumentParser(description="Pilih scan baseline + bulan 12 untuk diunduh dari IDA.")
    ap.add_argument("--kohort", default="kohort/kohort.csv")
    ap.add_argument("--ida", nargs="+", required=True, help="CSV Advanced Search IDA (boleh pola *.csv)")
    ap.add_argument("--tanpa-repeat", action="store_true",
                    help="hanya 1 scan per kunjungan (bawaan: scan utama + 1 cadangan jika ada)")
    ap.add_argument("--per-file", type=int, default=100)
    ap.add_argument("--keluaran", default=None)
    a = ap.parse_args()

    with open(a.kohort, newline="", encoding="utf-8") as f:
        kohort = list(csv.DictReader(f))
    kol_m2 = next(c for c in kohort[0] if c.startswith("EXAMDATE_M") and c != "EXAMDATE_BL")
    bulan2 = int(kol_m2.replace("EXAMDATE_M", ""))

    berkas = []
    for p in a.ida:
        berkas.extend(sorted(glob.glob(p)) if any(ch in p for ch in "*?") else [p])
    berkas = [b for b in berkas if Path(b).exists()]
    if not berkas:
        sys.exit("Tidak ada CSV IDA yang ditemukan.")
    ida = []
    for b in berkas:
        ida.extend(baca_csv(b))
    h = ida[0]
    k_img = kolom(h, "IMAGE ID", "IMAGE DATA ID", "IMAGEUID", "IMAGE_ID")
    k_sub = kolom(h, "SUBJECT ID", "SUBJECT", "PTID")
    k_tgl = kolom(h, "STUDY DATE", "ACQ DATE", "ACQUISITION DATE", "SCAN DATE")
    k_des = kolom(h, "DESCRIPTION", "IMAGE DESCRIPTION")
    k_pro = kolom(h, "IMAGING PROTOCOL", "FIELD STRENGTH", wajib=False)
    k_vis = kolom(h, "VISIT", "VISIT NAME", wajib=False)
    tulis(f"Membaca {len(berkas)} file CSV IDA, {len(ida)} baris.")

    scan = defaultdict(list)
    sudah = set()
    for r in ida:
        des = r[k_des]
        if not POLA_T1.search(des) or POLA_BUANG.search(des):
            continue
        t = ke_tanggal(r[k_tgl])
        if not t or r[k_img] in sudah:
            continue
        sudah.add(r[k_img])
        scan[r[k_sub]].append({"img": r[k_img], "tgl": t, "des": des,
                               "medan": medan(r.get(k_pro, "")) if k_pro else "?",
                               "visit": r.get(k_vis, "") if k_vis else "",
                               "repeat": bool(POLA_REPEAT.search(des))})

    terpilih, kurang, visit_terpakai = [], Counter(), Counter()
    for k in kohort:
        target = k["MEDAN_BL"]
        for nama, kol in (("baseline", "EXAMDATE_BL"), (f"bulan {bulan2}", kol_m2)):
            tk = ke_tanggal(k[kol])
            calon = [s for s in scan.get(k["PTID"], [])
                     if tk and abs((s["tgl"] - tk).days) <= WINDOW_HARI
                     and (target == "?" or s["medan"] in (target, "?"))]
            if not calon:
                kurang[nama] += 1
                continue
            # urutan: bukan "Repeat" dulu, lalu tanggal paling dekat
            calon.sort(key=lambda s: (s["repeat"], abs((s["tgl"] - tk).days)))
            ambil = calon[:1] if a.tanpa_repeat else calon[:2]
            for i, s in enumerate(ambil):
                terpilih.append({"PTID": k["PTID"], "KUNJUNGAN": nama, "PERAN": "utama" if i == 0 else "cadangan",
                                 "IMAGE_ID": s["img"], "TANGGAL": s["tgl"].strftime("%Y-%m-%d"),
                                 "DESKRIPSI": s["des"], "MEDAN": s["medan"], "VISIT_IDA": s["visit"],
                                 "LABEL": k["LABEL"], "FASE": k["FASE"]})
                visit_terpakai[s["visit"] or "(kolom Visit tidak ada)"] += 1

    out = Path(a.keluaran) if a.keluaran else Path(a.kohort).parent / "unduhan_penuh"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "daftar_scan.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(terpilih[0].keys()))
        w.writeheader()
        w.writerows(terpilih)
    ids = [t["IMAGE_ID"] for t in terpilih]
    n_file = 0
    for i in range(0, len(ids), a.per_file):
        n_file += 1
        (out / f"image_ids_{n_file:02d}.txt").write_text(",".join(ids[i:i + a.per_file]) + "\n", encoding="utf-8")

    n_utama = sum(1 for t in terpilih if t["PERAN"] == "utama")
    n_cad = len(terpilih) - n_utama
    lengkap = sum(1 for p in {t["PTID"] for t in terpilih}
                  if {t["KUNJUNGAN"] for t in terpilih if t["PTID"] == p and t["PERAN"] == "utama"} ==
                  {"baseline", f"bulan {bulan2}"})
    tulis(f"Subjek di kohort: {len(kohort)} | subjek dengan scan utama baseline + bulan {bulan2}: {lengkap}")
    tulis(f"Scan terpilih: {len(terpilih)} (utama {n_utama}, cadangan {n_cad})")
    tulis(f"Perkiraan ukuran unduhan: {len(terpilih) * MB_PER_SCAN / 1024:.1f} GB "
          f"(utama saja {n_utama * MB_PER_SCAN / 1024:.1f} GB)")
    if kurang:
        tulis("Kunjungan tanpa scan yang cocok (kekuatan medan / tanggal): "
              + ", ".join(f"{k}={n}" for k, n in kurang.items()))
    tulis("\nScan utama per kekuatan medan: " + ", ".join(
        f"{m}={n}" for m, n in sorted(Counter(t['MEDAN'] for t in terpilih if t['PERAN'] == 'utama').items())))
    tulis("Scan utama per deskripsi (10 teratas):")
    for d, n in Counter(t["DESKRIPSI"] for t in terpilih if t["PERAN"] == "utama").most_common(10):
        tulis(f"  {n:5d}  {d}")
    tulis("\nNama Visit di IDA untuk scan terpilih (untuk filter Visit jika Image ID tidak bisa dicari):")
    for v, n in visit_terpakai.most_common():
        tulis(f"  {n:5d}  {v}")
    tulis(f"\nDaftar Image ID: {n_file} file (maks. {a.per_file} per file) di {out.resolve()}")
    (out / "ringkasan_pilih_scan.txt").write_text("\n".join(_log) + "\n", encoding="utf-8")
    print("Hanya ringkasan_pilih_scan.txt yang aman dibagikan.")


if __name__ == "__main__":
    main()
