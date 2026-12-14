"""
buat_bids.py
============
Mengubah scan DICOM hasil unduhan IDA menjadi dataset BIDS, memakai daftar
scan terpilih dari pilih_scan.py (kohort/unduhan_penuh/daftar_scan.csv).
Hasilnya bisa langsung diproses dengan:  clinica run t1-linear BIDS CAPS -tsv ...

Kenapa tidak memakai `clinica convert adni-to-bids`?
  Untuk ADNI1/GO/2, konverter Clinica memilih citra olahan ADNI ("Scaled"/"N3m")
  dan, untuk citra Original, membuang nama yang mengandung "2" (MPRAGE GRAPPA2)
  atau "acc" (Accelerated ... IR-SPGR). Kita hanya mengunduh citra Original yang
  dipilih sendiri, jadi konversi dilakukan langsung dengan dcm2niix.

Dijalankan di WSL2 (butuh dcm2niix: conda install -c conda-forge dcm2niix).
Hanya pustaka bawaan Python. Aman dijalankan berulang: sesi yang sudah
dikonversi dilewati, sehingga bisa dijalankan lagi setiap ada zip baru yang
selesai diunduh dan diekstrak.

Contoh:
  # 1) cek scan mana yang sudah tersedia (tanpa konversi)
  python buat_bids.py --cek
  # 2) pilih 5 subjek uji coba dari yang sudah lengkap, lalu konversi
  python buat_bids.py --pilot 5
  # 3) konversi semua yang tersedia
  python buat_bids.py

Alamat bawaan (ubah dengan opsi):
  --daftar  ~/ta/kode/kohort/unduhan_penuh/daftar_scan.csv
  --raw     ~/ta/data/adni_raw        (hasil ekstrak semua zip)
  --bids    ~/ta/data/bids

Keluaran:
  BIDS/sub-ADNIxxxSyyyy/ses-M000/anat/sub-..._ses-M000_T1w.nii.gz (+ .json)
  BIDS/dataset_description.json, participants.tsv
  BIDS/code/hasil_konversi.csv        status per sesi                    [RAHASIA]
  BIDS/code/sessions_<nama>.tsv       daftar sesi untuk Clinica -tsv     [RAHASIA]
  BIDS/code/image_ids_belum_ada.txt   Image ID yang belum terunduh       [RAHASIA]
  BIDS/code/ringkasan_bids.txt        angka agregat                      [aman dibagikan]
"""

import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HOME = Path.home()
SESI = {"baseline": "ses-M000"}  # "bulan N" -> ses-M0NN ditambahkan otomatis
_log = []


def tulis(t=""):
    print(t)
    _log.append(str(t))


def nama_sesi(kunjungan):
    if kunjungan in SESI:
        return SESI[kunjungan]
    m = re.search(r"(\d+)", kunjungan)
    return "ses-M%03d" % int(m.group(1)) if m else None


def bids_id(ptid):
    return "sub-ADNI" + ptid.replace("_", "")


def norm_id(x):
    return re.sub(r"^I", "", str(x).strip(), flags=re.I)


def indeks_raw(raw):
    """Cari folder Image ID (I diikuti angka) di bawah folder hasil ekstrak."""
    idx = {}
    for akar, dirs, files in os.walk(raw):
        nama = os.path.basename(akar)
        if re.fullmatch(r"I\d+", nama) and files:
            idx[norm_id(nama)] = Path(akar)
    return idx


def medan_dari_angka(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "?"
    if v > 100:          # scanner GE lama (GENESIS_SIGNA) menulis dalam Gauss: 15000 = 1,5 T
        v = v / 10000.0
    return "1.5T" if v < 2 else "3T"


def medan_dari_json(nii):
    js = Path(str(nii).replace(".nii.gz", ".json"))
    try:
        return medan_dari_angka(json.loads(js.read_text()).get("MagneticFieldStrength"))
    except (OSError, ValueError):
        return None


def konversi(dicom_dir, tujuan_nii, dcm2niix):
    """Jalankan dcm2niix ke folder sementara, ambil NIfTI terbesar, pindahkan ke tujuan."""
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [dcm2niix, "-z", "y", "-b", "y", "-ba", "y", "-f", "img", "-o", tmp, str(dicom_dir)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        niis = sorted(Path(tmp).glob("*.nii.gz"), key=lambda p: p.stat().st_size, reverse=True)
        niis = [p for p in niis if "_ROI" not in p.name] or niis
        if not niis:
            return False, "dcm2niix tidak menghasilkan NIfTI: " + (r.stderr or r.stdout)[-300:].replace("\n", " "), {}
        utama = niis[0]
        js = utama.with_name(utama.name.replace(".nii.gz", ".json"))
        meta = {}
        if js.exists():
            try:
                meta = json.loads(js.read_text())
            except ValueError:
                meta = {}
        tujuan_nii.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(utama), tujuan_nii)
        if js.exists():
            shutil.move(str(js), str(tujuan_nii).replace(".nii.gz", ".json"))
        catatan = f"{len(niis)} keluaran dcm2niix, dipilih yang terbesar" if len(niis) > 1 else ""
        return True, catatan, meta


def main():
    ap = argparse.ArgumentParser(description="Konversi DICOM terpilih ke BIDS untuk Clinica t1-linear.")
    ap.add_argument("--daftar", default=str(HOME / "ta/kode/kohort/unduhan_penuh/daftar_scan.csv"))
    ap.add_argument("--raw", default=str(HOME / "ta/data/adni_raw"))
    ap.add_argument("--bids", default=str(HOME / "ta/data/bids"))
    ap.add_argument("--cek", action="store_true", help="hanya cek ketersediaan, tanpa konversi")
    ap.add_argument("--pilot", type=int, default=0, help="konversi N subjek uji coba dari yang sudah lengkap")
    ap.add_argument("--subjects", help="file berisi PTID (satu per baris) yang ingin dikonversi")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dcm2niix", default="dcm2niix")
    a = ap.parse_args()

    if not a.cek and shutil.which(a.dcm2niix) is None:
        sys.exit("dcm2niix tidak ditemukan. Aktifkan env clinica atau: conda install -c conda-forge dcm2niix")
    daftar_path = Path(a.daftar).expanduser()
    if not daftar_path.exists():
        sys.exit(f"Tidak ada: {daftar_path}")
    with open(daftar_path, newline="", encoding="utf-8") as f:
        daftar = [r for r in csv.DictReader(f) if r["PERAN"] == "utama"]

    raw = Path(a.raw).expanduser()
    if not raw.exists():
        sys.exit(f"Folder hasil ekstrak tidak ada: {raw}")
    idx = indeks_raw(raw)

    per_sub = defaultdict(dict)
    info_sub = {}
    for r in daftar:
        ses = nama_sesi(r["KUNJUNGAN"])
        per_sub[r["PTID"]][ses] = r
        info_sub[r["PTID"]] = r
    sesi_wajib = sorted({s for d in per_sub.values() for s in d})
    lengkap = [p for p, d in per_sub.items() if all(norm_id(d[s]["IMAGE_ID"]) in idx for s in sesi_wajib if s in d)
               and len(d) == len(sesi_wajib)]
    sebagian = [p for p, d in per_sub.items() if p not in lengkap and any(norm_id(x["IMAGE_ID"]) in idx for x in d.values())]

    tulis(f"Scan terpilih (utama): {len(daftar)} | folder Image ID ditemukan di {raw.name}/: {len(idx)}")
    tulis(f"Subjek: {len(per_sub)} | lengkap ({' + '.join(sesi_wajib)}): {len(lengkap)} | "
          f"baru sebagian: {len(sebagian)} | belum ada: {len(per_sub) - len(lengkap) - len(sebagian)}")
    tulis("Subjek lengkap per fase: " + ", ".join(
        f"{f}={n}" for f, n in sorted(Counter(info_sub[p]['FASE'] for p in lengkap).items())))

    # ---- tentukan subjek yang dikonversi
    if a.subjects:
        pilih = [l.strip() for l in Path(a.subjects).expanduser().read_text().splitlines() if l.strip()]
        pilih = [p for p in pilih if p in lengkap]
        nama = Path(a.subjects).stem
    elif a.pilot:
        rng = random.Random(a.seed)
        grup = defaultdict(list)
        for p in sorted(lengkap):
            grup[(info_sub[p]["FASE"], info_sub[p]["LABEL"])].append(p)
        kunci = sorted(grup)
        rng.shuffle(kunci)
        pilih = []
        while len(pilih) < a.pilot and any(grup.values()):
            for k in kunci:  # ambil bergiliran dari tiap kombinasi fase x label
                if grup[k] and len(pilih) < a.pilot:
                    pilih.append(grup[k].pop(rng.randrange(len(grup[k]))))
        nama = "pilot%d" % a.pilot
        tulis("\nSubjek uji coba: " + "; ".join(
            f"{info_sub[p]['FASE']} {info_sub[p]['LABEL']} {info_sub[p]['MEDAN']}" for p in pilih))
    else:
        pilih = sorted(lengkap)
        nama = "tersedia"

    # daftar Image ID yang belum ditemukan -> bisa ditempel ke kolom Image ID di IDA
    belum = sorted(r["IMAGE_ID"] for r in daftar if norm_id(r["IMAGE_ID"]) not in idx)
    folder_code = Path(a.bids).expanduser() / "code"
    folder_code.mkdir(parents=True, exist_ok=True)
    (folder_code / "image_ids_belum_ada.txt").write_text(",".join(belum) + "\n", encoding="utf-8")
    tulis(f"Scan belum ada: {len(belum)}" + (f" -> daftar Image ID di {folder_code / 'image_ids_belum_ada.txt'}"
                                              if belum else " (semua scan sudah ada)"))
    kosong = [p for p in idx.values() if not any(f.is_file() and f.stat().st_size > 0 for f in p.iterdir())]
    if kosong:
        tulis(f"PERINGATAN: {len(kosong)} folder Image ID berisi file kosong (kemungkinan zip rusak).")

    if a.cek:
        _simpan_ringkasan(folder_code)
        return

    bids = Path(a.bids).expanduser()
    (bids / "code").mkdir(parents=True, exist_ok=True)
    dd = bids / "dataset_description.json"
    if not dd.exists():
        dd.write_text(json.dumps({"Name": "ADNI MCI longitudinal (TA)", "BIDSVersion": "1.7.0",
                                  "DatasetType": "raw"}, indent=2))

    log_path = bids / "code" / "hasil_konversi.csv"
    lama = {}
    if log_path.exists():
        with open(log_path, newline="", encoding="utf-8") as f:
            lama = {(r["PTID"], r["SESI"]): r for r in csv.DictReader(f)}

    status, cocok_medan, pabrik = Counter(), Counter(), Counter()
    for i, p in enumerate(pilih, 1):
        sid = bids_id(p)
        for ses, r in sorted(per_sub[p].items()):
            nii = bids / sid / ses / "anat" / f"{sid}_{ses}_T1w.nii.gz"
            if nii.exists():
                status["sudah ada (dilewati)"] += 1
                continue
            ok, cat, meta = konversi(idx[norm_id(r["IMAGE_ID"])], nii, a.dcm2niix)
            m_dicom = medan_dari_angka(meta.get("MagneticFieldStrength"))
            if ok:
                status["berhasil"] += 1
                cocok_medan["sesuai" if m_dicom == r["MEDAN"] or r["MEDAN"] == "?" else
                            f"BEDA (daftar {r['MEDAN']}, DICOM {m_dicom})"] += 1
                pabrik[meta.get("Manufacturer", "?")] += 1
            else:
                status["gagal"] += 1
            lama[(p, ses)] = {"PTID": p, "PARTICIPANT_ID": sid, "SESI": ses, "IMAGE_ID": r["IMAGE_ID"],
                              "STATUS": "berhasil" if ok else "gagal", "CATATAN": cat,
                              "MEDAN_DAFTAR": r["MEDAN"], "MEDAN_DICOM": m_dicom,
                              "MANUFACTURER": meta.get("Manufacturer", ""), "LABEL": r["LABEL"], "FASE": r["FASE"]}
        if i % 25 == 0:
            print(f"  ... {i}/{len(pilih)} subjek")

    # hitung ulang medan DICOM dari sidecar JSON untuk semua sesi (termasuk yang dikonversi sebelumnya)
    ulang = Counter()
    for r in lama.values():
        if r["STATUS"] != "berhasil":
            continue
        m = medan_dari_json(bids / r["PARTICIPANT_ID"] / r["SESI"] / "anat" / f"{r['PARTICIPANT_ID']}_{r['SESI']}_T1w.nii.gz")
        if m:
            r["MEDAN_DICOM"] = m
        ulang["sesuai" if r["MEDAN_DICOM"] == r["MEDAN_DAFTAR"] or "?" in (r["MEDAN_DAFTAR"], r["MEDAN_DICOM"])
              else f"BEDA (daftar {r['MEDAN_DAFTAR']}, DICOM {r['MEDAN_DICOM']})"] += 1
        if r["MEDAN_DICOM"] == "?":
            ulang["header DICOM tanpa kekuatan medan (dipakai nilai daftar)"] += 1

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        kolom =["PTID", "PARTICIPANT_ID", "SESI", "IMAGE_ID", "STATUS", "CATATAN",
                 "MEDAN_DAFTAR", "MEDAN_DICOM", "MANUFACTURER", "LABEL", "FASE"]
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        w.writerows(sorted(lama.values(), key=lambda r: (r["PTID"], r["SESI"])))

    # participants.tsv dan daftar sesi untuk Clinica (hanya sesi yang berhasil)
    berhasil = [r for r in lama.values() if r["STATUS"] == "berhasil"]
    with open(bids / "participants.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["participant_id"])
        for sid in sorted({r["PARTICIPANT_ID"] for r in berhasil}):
            w.writerow([sid])
    sesi_pilih = [r for r in berhasil if r["PTID"] in set(pilih)]
    tsv = bids / "code" / f"sessions_{nama}.tsv"
    with open(tsv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["participant_id", "session_id"])
        for r in sorted(sesi_pilih, key=lambda r: (r["PARTICIPANT_ID"], r["SESI"])):
            w.writerow([r["PARTICIPANT_ID"], r["SESI"]])

    tulis(f"\nKonversi {len(pilih)} subjek: " + ", ".join(f"{k}={n}" for k, n in status.items()))
    if ulang:
        tulis("Kekuatan medan semua sesi (daftar vs header DICOM): " + ", ".join(f"{k}={n}" for k, n in ulang.items()))
    if pabrik:
        tulis("Manufacturer: " + ", ".join(f"{k}={n}" for k, n in pabrik.most_common()))
    gagal = [r for r in lama.values() if r["STATUS"] == "gagal"]
    if gagal:
        tulis(f"Sesi gagal total: {len(gagal)} (lihat code/hasil_konversi.csv)")
    tulis(f"Daftar sesi untuk Clinica: {tsv}")
    _simpan_ringkasan(bids / "code")


def _simpan_ringkasan(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ringkasan_bids.txt").write_text("\n".join(_log) + "\n", encoding="utf-8")
    print(f"\nRingkasan: {folder / 'ringkasan_bids.txt'} (aman dibagikan)")


if __name__ == "__main__":
    main()
