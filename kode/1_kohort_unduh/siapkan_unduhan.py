"""
siapkan_unduhan.py
==================
Menyiapkan daftar subjek untuk pencarian dan unduhan di IDA LONI, dari
kohort/kohort.csv hasil buat_kohort.py.

Hanya pustaka bawaan Python (bisa di Windows maupun WSL2).

Contoh:
  python siapkan_unduhan.py
  python siapkan_unduhan.py --kohort kohort/kohort.csv --per-bagian 100 --seed 42

Keluaran (folder kohort/unduhan/):
  ida_bagian_01.txt, ida_bagian_02.txt, ...  PTID dipisah koma, untuk kolom
                                             "Subject ID" di Advanced Search IDA
  pilot5.txt                                 5 subjek uji coba, satu per baris (Clinica)
  pilot5_ida.txt                             5 subjek uji coba, dipisah koma (IDA)
  pilot5_sessions.tsv                        sesi baseline + bulan 12 (Clinica -tsv)
  pilot5_ringkasan.txt                       fase/label/kekuatan medan pilot (tanpa PTID)

Semua file kecuali pilot5_ringkasan.txt berisi PTID ADNI: jangan dibagikan.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

# Komposisi pilot: variasi fase, label, dan kekuatan medan.
RENCANA_PILOT = [
    ("ADNI1", "pMCI"),
    ("ADNI1", "sMCI"),
    ("ADNI2", "pMCI"),
    ("ADNI3", "sMCI"),
    ("ADNIGO", "sMCI"),
]


def main():
    ap = argparse.ArgumentParser(description="Siapkan daftar subjek untuk IDA dan pilot.")
    ap.add_argument("--kohort", default="kohort/kohort.csv")
    ap.add_argument("--per-bagian", type=int, default=100,
                    help="jumlah PTID per file pencarian IDA (bawaan 100)")
    ap.add_argument("--seed", type=int, default=42, help="seed pemilihan pilot (bawaan 42)")
    ap.add_argument("--keluaran", default=None, help="folder keluaran (bawaan: <folder kohort>/unduhan)")
    a = ap.parse_args()

    path = Path(a.kohort)
    if not path.exists():
        sys.exit(f"File tidak ditemukan: {path}. Jalankan buat_kohort.py dulu.")
    with open(path, newline="", encoding="utf-8") as f:
        kohort = list(csv.DictReader(f))
    if not kohort:
        sys.exit("kohort.csv kosong.")

    out = Path(a.keluaran) if a.keluaran else path.parent / "unduhan"
    out.mkdir(parents=True, exist_ok=True)

    # ---- daftar untuk pencarian IDA, dibagi per N subjek
    ptid = sorted(k["PTID"] for k in kohort)
    n_bagian = 0
    for i in range(0, len(ptid), a.per_bagian):
        n_bagian += 1
        (out / f"ida_bagian_{n_bagian:02d}.txt").write_text(",".join(ptid[i:i + a.per_bagian]) + "\n",
                                                             encoding="utf-8")

    # ---- pilihan pilot
    rng = random.Random(a.seed)
    kolom_m2 = next((c for c in kohort[0] if c.startswith("EXAMDATE_M") and c != "EXAMDATE_BL"), None)
    bulan2 = int(kolom_m2.replace("EXAMDATE_M", "")) if kolom_m2 else 12
    terpilih = []
    for fase, label in RENCANA_PILOT:
        calon = [k for k in kohort if k["FASE"] == fase and k["LABEL"] == label and k not in terpilih]
        if not calon:  # cadangan: fase apa pun dengan label yang sama
            calon = [k for k in kohort if k["LABEL"] == label and k not in terpilih]
        calon.sort(key=lambda k: k["PTID"])
        if calon:
            terpilih.append(rng.choice(calon))

    (out / "pilot5.txt").write_text("\n".join(k["PTID"] for k in terpilih) + "\n", encoding="utf-8")
    (out / "pilot5_ida.txt").write_text(",".join(k["PTID"] for k in terpilih) + "\n", encoding="utf-8")
    with open(out / "pilot5_sessions.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["participant_id", "session_id"])
        for k in terpilih:
            for m in (0, bulan2):
                w.writerow([k["PARTICIPANT_ID"], "ses-M%03d" % m])

    baris = [f"Pilot {len(terpilih)} subjek (seed {a.seed}):"]
    for i, k in enumerate(terpilih, 1):
        baris.append(f"  {i}. fase {k['FASE']:7s} label {k['LABEL']}  medan {k.get('MEDAN_BL', '?')}"
                     + (f"  konversi bln {k['BULAN_KONVERSI']}" if k.get("BULAN_KONVERSI") else ""))
    baris.append(f"\nDaftar pencarian IDA: {len(ptid)} subjek dalam {n_bagian} file "
                 f"(maks. {a.per_bagian} per file).")
    (out / "pilot5_ringkasan.txt").write_text("\n".join(baris) + "\n", encoding="utf-8")
    print("\n".join(baris))
    print(f"\nFile tersimpan di: {out.resolve()}")
    print("Hanya pilot5_ringkasan.txt yang aman dibagikan.")


if __name__ == "__main__":
    main()
