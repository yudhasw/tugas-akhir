"""
buat_kohort.py
==============
Membentuk kohort penelitian prediksi konversi MCI -> Alzheimer dari MRI
longitudinal (baseline + bulan 12) memakai ADNIMERGE.

Hanya memakai pustaka bawaan Python (tanpa pandas), sehingga bisa dijalankan
di Windows maupun WSL2.

Definisi (bawaan: scan kedua bulan 12, jendela 36 bulan):
  - Subjek MCI : DX_bl = EMCI atau LMCI
  - Dua MRI    : kunjungan bulan 0 dan bulan S sama-sama punya MRI T1
                 (perkiraan dari kolom FreeSurfer ADNIMERGE, atau dari CSV
                 hasil Advanced Search IDA lewat --ida)
  - pMCI       : diagnosis Dementia pertama setelah bulan S, paling lambat bulan H
  - sMCI       : tidak pernah Dementia sampai bulan H dan punya kunjungan
                 pada/sesudah bulan H (subjek yang kembali ke CN tetap sMCI)
  - Dikeluarkan: tanpa dua MRI, konversi pada/sebelum bulan S,
                 follow-up kurang dari H bulan

Contoh pemakaian:
  python buat_kohort.py --adnimerge ADNIMERGE.csv
  python buat_kohort.py --adnimerge ADNIMERGE.csv --ida ida_search.csv
  python buat_kohort.py --adnimerge ADNIMERGE.csv --ida ida_1.csv ida_2.csv ida_3.csv
  python buat_kohort.py --adnimerge ADNIMERGE.csv --scan2 12 --jendela 48 --keluaran hasil_48

Keluaran (di folder --keluaran, bawaan "kohort"):
  kohort.csv             per subjek: label, tanggal, kekuatan medan, demografi  [RAHASIA]
  subjects.txt           satu PTID per baris (untuk Clinica --subjects_list)    [RAHASIA]
  subjects_ida.txt       PTID dipisah koma (untuk kolom Subject ID di IDA)      [RAHASIA]
  sessions_clinica.tsv   participant_id + session_id untuk Clinica -tsv         [RAHASIA]
  ringkasan_kohort.txt   angka agregat saja                                     [aman dibagikan]

File bertanda RAHASIA berisi data per subjek ADNI: jangan diunggah ke mana pun.
"""

import argparse
import csv
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

KOLOM_MRI_FS = ["HIPPOCAMPUS", "WHOLEBRAIN", "VENTRICLES"]
WINDOW_HARI = 90
KOSONG = {"", "NA", "NAN", "-4", "-1", "NONE"}

_log = []


def tulis(t=""):
    print(t)
    _log.append(str(t))


# ----------------------------------------------------------------------------- utilitas
def kosong(v):
    return v is None or str(v).strip().upper() in KOSONG


def ke_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def ke_tanggal(v):
    v = (v or "").strip()
    if not v:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(
                v[:10] if fmt.startswith("%Y") else v.split(" ")[0], fmt
            )
        except ValueError:
            continue
    return None


def baca_csv(path):
    path = Path(path)
    if not path.exists():
        sys.exit(f"File tidak ditemukan: {path}")
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        return [
            {(k or "").strip().upper(): (v or "").strip() for k, v in r.items()}
            for r in rd
        ]


def medan(v):
    """Ubah teks FLDSTRENG ('1.5 Tesla MRI', '3 Tesla MRI') menjadi '1.5T' / '3T' / '?'."""
    v = (v or "").lower()
    if "1.5" in v:
        return "1.5T"
    if re.search(r"\b3(\.0)?\b", v):
        return "3T"
    return "?"


def ptid_ke_bids(ptid):
    """XXX_S_XXXX -> sub-ADNIXXXSXXXX (format ID Clinica)."""
    return "sub-ADNI" + ptid.replace("_", "")


def rata(xs):
    xs = [x for x in xs if x is not None]
    return (
        (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0, len(xs))
        if xs
        else (None, None, 0)
    )


# ----------------------------------------------------------------------------- muat data
def muat_adnimerge(path):
    rows = baca_csv(path)
    if not rows:
        sys.exit("ADNIMERGE kosong atau tidak terbaca.")
    wajib = ["RID", "PTID", "VISCODE", "DX_BL", "DX", "EXAMDATE"]
    kurang = [c for c in wajib if c not in rows[0]]
    if kurang:
        sys.exit(f"Kolom wajib tidak ada di ADNIMERGE: {kurang}")
    kol_fs = [c for c in KOLOM_MRI_FS if c in rows[0]]
    for r in rows:
        b = ke_float(r.get("M"))
        if b is None:
            vc = r["VISCODE"].lower()
            m = re.match(r"m(\d+)", vc)
            b = 0.0 if vc == "bl" else (float(m.group(1)) if m else None)
        r["_BULAN"] = b
        r["_TGL"] = ke_tanggal(r["EXAMDATE"])
        r["_DEM"] = "dementia" in r["DX"].lower()
        r["_MRI"] = any(not kosong(r.get(c)) for c in kol_fs)
    return rows


def pasang_mri_ida(rows, paths):
    """Tandai kunjungan yang punya scan T1 di CSV IDA (Subject + Acq Date <= 90 hari).
    paths boleh berisi beberapa CSV (misalnya hasil pencarian yang dibagi per 100 subjek).
    """
    import glob

    berkas = []
    for (
        p
    ) in (
        paths
    ):  # dukung pola seperti idaSearch*.csv (Command Prompt tidak mengembangkannya)
        cocok = sorted(glob.glob(p)) if any(ch in p for ch in "*?") else [p]
        if not cocok:
            sys.exit(f"Tidak ada file yang cocok dengan pola: {p}")
        berkas.extend(cocok)
    for p in berkas:
        if not Path(p).exists():
            sys.exit(
                f"File tidak ditemukan: {p}\n"
                "CSV ini dibuat dari tombol CSV di hasil Advanced Search IDA (langkah 2). "
                "Cek nama file (IDA biasanya menamainya idaSearch_<tanggal>.csv) dan foldernya, "
                "atau pakai path lengkap."
            )
    print(f"Membaca {len(berkas)} file CSV IDA.")
    ida = []
    for p in berkas:
        ida.extend(baca_csv(p))
    if not ida:
        tulis("CSV IDA kosong; memakai perkiraan FreeSurfer.")
        return False
    k_sub = next((k for k in ida[0] if k in ("SUBJECT", "SUBJECT ID", "PTID")), None)
    k_tgl = next(
        (
            k
            for k in ida[0]
            if k in ("ACQ DATE", "ACQUISITION DATE", "SCAN DATE", "STUDY DATE")
        ),
        None,
    )
    k_des = next((k for k in ida[0] if k in ("DESCRIPTION", "IMAGE DESCRIPTION")), None)
    k_med = next((k for k in ida[0] if "FIELD" in k and "STRENGTH" in k), None)
    if not k_sub or not k_tgl:
        tulis(
            f"CSV IDA tidak punya kolom Subject / Acq Date (kolom: {list(ida[0])[:10]}); "
            "memakai perkiraan FreeSurfer."
        )
        return False
    pola_t1 = re.compile(r"mp-?rage|ir-?f?spgr|spgr", re.I)
    pola_buang = re.compile(r"localizer|calibration|scout|3-plane|survey", re.I)
    scan = defaultdict(list)
    for r in ida:
        des = r.get(k_des, "") if k_des else ""
        if k_des and (not pola_t1.search(des) or pola_buang.search(des)):
            continue
        t = ke_tanggal(r[k_tgl])
        if t:
            scan[r[k_sub]].append((t, medan(r.get(k_med, "")) if k_med else "?"))
    for r in rows:
        cocok = sorted(
            (abs((t - r["_TGL"]).days), m)
            for t, m in scan.get(r["PTID"], [])
            if r["_TGL"] and abs((t - r["_TGL"]).days) <= WINDOW_HARI
        )
        r["_MRI"] = bool(cocok)
        if cocok and cocok[0][1] != "?":
            r["_MEDAN_IDA"] = cocok[0][1]
    tulis(
        f"Ketersediaan MRI dari CSV IDA: {sum(len(v) for v in scan.values())} scan T1 "
        f"dari {len(scan)} subjek (toleransi {WINDOW_HARI} hari)."
    )
    return True


# ----------------------------------------------------------------------------- inti
def bentuk_kohort(rows, s, h, fase=None):
    per_subjek = defaultdict(list)
    for r in rows:
        if r["DX_BL"] not in ("EMCI", "LMCI"):
            continue
        if fase and r.get("ORIGPROT") not in fase:
            continue
        per_subjek[r["RID"]].append(r)

    alasan = Counter()
    kohort = []
    for rid, g in per_subjek.items():
        bl = [r for r in g if r["_BULAN"] == 0 and r["_MRI"]]
        v2 = [r for r in g if r["_BULAN"] == s and r["_MRI"]]
        if not bl or not v2:
            alasan["tanpa dua MRI"] += 1
            continue
        dem = [r["_BULAN"] for r in g if r["_DEM"] and r["_BULAN"] is not None]
        pertama = min(dem) if dem else None
        if pertama is not None and pertama <= s:
            alasan[f"konversi pada/sebelum bulan {s}"] += 1
            continue
        if pertama is not None and pertama <= h:
            label = "pMCI"
        elif any(r["_BULAN"] is not None and r["_BULAN"] >= h for r in g):
            label = "sMCI"
        else:
            alasan[f"follow-up kurang dari {h} bulan"] += 1
            continue
        b, v = bl[0], v2[0]
        kohort.append(
            {
                "RID": rid,
                "PTID": b["PTID"],
                "PARTICIPANT_ID": ptid_ke_bids(b["PTID"]),
                "LABEL": label,
                "Y": 1 if label == "pMCI" else 0,
                "BULAN_KONVERSI": (
                    "" if pertama is None or label == "sMCI" else int(pertama)
                ),
                "BULAN_TERAKHIR": int(
                    max(r["_BULAN"] for r in g if r["_BULAN"] is not None)
                ),
                "FASE": b.get("ORIGPROT", ""),
                "DX_BL": b["DX_BL"],
                "EXAMDATE_BL": b["EXAMDATE"],
                "EXAMDATE_M%02d" % s: v["EXAMDATE"],
                "MEDAN_BL": b.get("_MEDAN_IDA") or medan(b.get("FLDSTRENG", "")),
                "MEDAN_M%02d" % s: v.get("_MEDAN_IDA") or medan(v.get("FLDSTRENG", "")),
                "AGE": b.get("AGE", ""),
                "PTGENDER": b.get("PTGENDER", ""),
                "PTEDUCAT": b.get("PTEDUCAT", ""),
                "APOE4": b.get("APOE4", ""),
            }
        )
    return kohort, alasan, len(per_subjek)


def ringkas(kohort, alasan, n_awal, s, h):
    n_p = sum(1 for k in kohort if k["LABEL"] == "pMCI")
    n_s = len(kohort) - n_p
    tulis(f"Konfigurasi: scan kedua bulan {s}, jendela konversi {h} bulan")
    tulis(f"Subjek MCI baseline (EMCI + LMCI): {n_awal}")
    for a, n in alasan.most_common():
        tulis(f"  dikeluarkan - {a}: {n}")
    tulis(
        f"KOHORT FINAL: {len(kohort)} subjek  |  pMCI = {n_p}  |  sMCI = {n_s}"
        + (f"  |  rasio sMCI:pMCI = {n_s / n_p:.2f}" if n_p else "")
    )

    tulis("\nPer fase pendaftaran (ORIGPROT):")
    per_fase = Counter((k["FASE"], k["LABEL"]) for k in kohort)
    for f in sorted({k["FASE"] for k in kohort}):
        tulis(
            f"  {f or '?':8s} pMCI = {per_fase[(f, 'pMCI')]:4d}   sMCI = {per_fase[(f, 'sMCI')]:4d}"
        )

    kb, k2 = "MEDAN_BL", "MEDAN_M%02d" % s
    tulis("\nKekuatan medan (baseline -> bulan %d):" % s)
    for (a, b), n in sorted(Counter((k[kb], k[k2]) for k in kohort).items()):
        tulis(f"  {a:5s} -> {b:5s} : {n}")
    beda = sum(1 for k in kohort if "?" not in (k[kb], k[k2]) and k[kb] != k[k2])
    tak = sum(1 for k in kohort if "?" in (k[kb], k[k2]))
    tulis(f"  berganti kekuatan medan (keduanya tercatat): {beda}")
    if tak:
        tulis(
            f"  '?' = tidak tercatat di ADNIMERGE: {tak} subjek "
            "(jalankan dengan --ida yang memuat kolom Field Strength untuk melengkapi)"
        )

    tulis("\nProporsi pMCI per kekuatan medan baseline (cek perancu scanner):")
    for m in sorted({k[kb] for k in kohort}):
        g = [k for k in kohort if k[kb] == m]
        n_pm = sum(k["Y"] for k in g)
        tulis(
            f"  {m:5s}: {n_pm:4d} pMCI dari {len(g):4d} subjek ({100 * n_pm / len(g):.0f}%)"
        )
    tulis("Proporsi pMCI per fase:")
    for f in sorted({k["FASE"] for k in kohort}):
        g = [k for k in kohort if k["FASE"] == f]
        n_pm = sum(k["Y"] for k in g)
        tulis(
            f"  {f or '?':8s}: {n_pm:4d} dari {len(g):4d} ({100 * n_pm / len(g):.0f}%)"
        )

    tulis("\nDemografi baseline (rata-rata ± SD):")
    for lab in ("pMCI", "sMCI"):
        g = [k for k in kohort if k["LABEL"] == lab]
        if not g:
            continue
        um = rata([ke_float(k["AGE"]) for k in g])
        pd = rata([ke_float(k["PTEDUCAT"]) for k in g])
        ap = [ke_float(k["APOE4"]) for k in g if ke_float(k["APOE4"]) is not None]
        pr = sum(1 for k in g if k["PTGENDER"].lower().startswith("m"))
        lmci = sum(1 for k in g if k["DX_BL"] == "LMCI")
        tulis(
            f"  {lab}: n = {len(g)}"
            + (f", usia {um[0]:.1f} ± {um[1]:.1f}" if um[0] is not None else "")
            + (
                f", pendidikan {pd[0]:.1f} ± {pd[1]:.1f} th"
                if pd[0] is not None
                else ""
            )
            + f", laki-laki {100 * pr / len(g):.0f}%"
            + (
                f", APOE4 pembawa {100 * sum(1 for a in ap if a >= 1) / len(ap):.0f}%"
                if ap
                else ""
            )
            + f", LMCI {100 * lmci / len(g):.0f}%"
        )

    bk = [k["BULAN_KONVERSI"] for k in kohort if k["LABEL"] == "pMCI"]
    if bk:
        tulis(
            "\nBulan konversi pMCI: "
            + ", ".join(f"bln {m}: {n}" for m, n in sorted(Counter(bk).items()))
        )


def simpan(kohort, folder, s):
    folder.mkdir(parents=True, exist_ok=True)
    if not kohort:
        return
    with open(folder / "kohort.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(kohort[0].keys()))
        w.writeheader()
        w.writerows(kohort)
    ptid = [k["PTID"] for k in kohort]
    (folder / "subjects.txt").write_text("\n".join(ptid) + "\n", encoding="utf-8")
    (folder / "subjects_ida.txt").write_text(",".join(ptid) + "\n", encoding="utf-8")
    # Clinica versi baru memakai ses-M000 / ses-M012 (3 digit). Jika versi Clinica kamu
    # memakai ses-M00 / ses-M12, ganti dengan opsi --sesi-2digit.
    with open(folder / "sessions_clinica.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["participant_id", "session_id"])
        for k in kohort:
            for m in (0, s):
                w.writerow([k["PARTICIPANT_ID"], SESI_FMT % m])


SESI_FMT = "ses-M%03d"


def main():
    global SESI_FMT
    ap = argparse.ArgumentParser(
        description="Bentuk kohort pMCI/sMCI longitudinal dari ADNIMERGE."
    )
    ap.add_argument("--adnimerge", required=True, help="path ADNIMERGE.csv")
    ap.add_argument(
        "--ida",
        nargs="+",
        help="satu atau beberapa CSV hasil Advanced Search IDA (opsional, lebih akurat)",
    )
    ap.add_argument(
        "--scan2", type=int, default=12, help="bulan scan kedua (bawaan 12)"
    )
    ap.add_argument(
        "--jendela",
        type=int,
        default=36,
        help="batas akhir konversi dalam bulan (bawaan 36)",
    )
    ap.add_argument(
        "--fase", nargs="*", help="batasi fase ORIGPROT, misalnya --fase ADNI2 ADNI3"
    )
    ap.add_argument(
        "--keluaran", default="kohort", help="folder keluaran (bawaan 'kohort')"
    )
    ap.add_argument(
        "--sesi-2digit",
        action="store_true",
        help="pakai ses-M00/ses-M12 untuk Clinica lama",
    )
    a = ap.parse_args()
    if a.jendela <= a.scan2:
        sys.exit("--jendela harus lebih besar dari --scan2.")
    if a.sesi_2digit:
        SESI_FMT = "ses-M%02d"

    rows = muat_adnimerge(a.adnimerge)
    if not (a.ida and pasang_mri_ida(rows, a.ida)):
        tulis(
            "Ketersediaan MRI diperkirakan dari kolom FreeSurfer ADNIMERGE "
            "(jalankan ulang dengan --ida untuk angka yang lebih akurat)."
        )
    tulis(f"Waktu dijalankan: {datetime.now():%Y-%m-%d %H:%M}\n")

    kohort, alasan, n_awal = bentuk_kohort(
        rows, a.scan2, a.jendela, set(a.fase) if a.fase else None
    )
    ringkas(kohort, alasan, n_awal, a.scan2, a.jendela)

    folder = Path(a.keluaran)
    simpan(kohort, folder, a.scan2)
    (folder / "ringkasan_kohort.txt").write_text(
        "\n".join(_log) + "\n", encoding="utf-8"
    )
    print(f"\nSelesai. File tersimpan di folder: {folder.resolve()}")
    print(
        "Yang AMAN dibagikan hanya ringkasan_kohort.txt. File lain berisi data per subjek ADNI."
    )


if __name__ == "__main__":
    main()
