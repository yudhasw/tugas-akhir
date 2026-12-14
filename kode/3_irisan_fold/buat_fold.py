"""
buat_fold.py
============
Membagi subjek kohort ke dalam 5 fold (stratified k-fold) pada TINGKAT SUBJEK,
satu kali, untuk dipakai sama persis oleh M1 dan M2.

Aturan (sesuai Bab III proposal):
  - Strata = LABEL (pMCI/sMCI) x kekuatan medan (1,5 T / 3 T).
  - Setiap fold bergiliran menjadi data uji (sekitar 20% subjek).
  - Dari 4 fold sisanya, 15% subjek (terstratifikasi) menjadi data validasi,
    sisanya data latih.
  - Kedua scan (baseline dan bulan 12) satu subjek selalu berada di bagian yang sama.
  - Hanya pustaka bawaan Python (Windows maupun WSL2).

Contoh:
  python3 -I buat_fold.py --kohort kohort/kohort.csv --slices /mnt/d/TA/data/slices
  python buat_fold.py --kohort kohort\\kohort.csv --slices D:\\TA\\data\\slices

Keluaran (folder yang sama dengan --kohort, atau --keluaran):
  folds.json             pembagian subjek per fold                [RAHASIA, berisi PTID]
  ringkasan_fold.txt     jumlah per fold, kelas, medan, fase      [aman dibagikan]

PENTING: buat sekali, lalu JANGAN dibuat ulang. Semua pelatihan memakai file yang sama.
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

_log = []


def tulis(t=""):
    print(t)
    _log.append(str(t))


def bagi_strata(subjek, strata, k, seed):
    """Stratified k-fold sederhana: tiap strata diacak lalu dibagi bergiliran."""
    rng = random.Random(seed)
    per = defaultdict(list)
    for s in subjek:
        per[strata[s]].append(s)
    fold = [[] for _ in range(k)]
    mulai = 0
    for key in sorted(per):
        anggota = sorted(per[key])
        rng.shuffle(anggota)
        for i, s in enumerate(anggota):
            fold[(mulai + i) % k].append(s)
        mulai = (mulai + len(anggota)) % k   # agar sisa pembagian tidak menumpuk di fold awal
    return [sorted(f) for f in fold]


def ambil_validasi(latih, strata, proporsi, seed):
    rng = random.Random(seed)
    per = defaultdict(list)
    for s in latih:
        per[strata[s]].append(s)
    val = []
    for key in sorted(per):
        anggota = sorted(per[key])
        rng.shuffle(anggota)
        n = max(1, round(proporsi * len(anggota))) if len(anggota) >= 4 else 0
        val.extend(anggota[:n])
    return sorted(val), sorted(set(latih) - set(val))


def pid(ptid):
    return "sub-ADNI" + ptid.replace("_", "")


def main():
    ap = argparse.ArgumentParser(description="Buat pembagian 5-fold tingkat subjek.")
    ap.add_argument("--kohort", required=True)
    ap.add_argument("--slices", default=None, help="folder .npy; dipakai untuk memastikan kedua scan ada")
    ap.add_argument("--keluarkan", default=None, help="file PTID (satu per baris) yang dikeluarkan karena QC")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keluaran", default=None)
    ap.add_argument("--timpa", action="store_true", help="izinkan menimpa folds.json yang sudah ada")
    a = ap.parse_args()

    out = Path(a.keluaran) if a.keluaran else Path(a.kohort).parent
    out.mkdir(parents=True, exist_ok=True)
    target = out / "folds.json"
    if target.exists() and not a.timpa:
        sys.exit(f"{target} sudah ada. Pembagian fold tidak boleh dibuat ulang. "
                 "Pakai --timpa hanya jika memang disengaja (misalnya kohort berubah).")

    with open(a.kohort, newline="", encoding="utf-8") as f:
        kohort = list(csv.DictReader(f))
    k_medan = "MEDAN_BL" if "MEDAN_BL" in kohort[0] else None
    if not k_medan:
        sys.exit("Kolom MEDAN_BL tidak ada di kohort.csv.")

    buang = set()
    if a.keluarkan:
        buang = {b.strip() for b in Path(a.keluarkan).read_text().splitlines() if b.strip()}

    subjek, strata, info = [], {}, {}
    hilang = 0
    for r in kohort:
        p = r["PTID"]
        if p in buang:
            continue
        if a.slices:
            ada = all((Path(a.slices) / f"{pid(p)}_{s}.npy").exists() for s in ("ses-M000", "ses-M012"))
            if not ada:
                hilang += 1
                continue
        subjek.append(p)
        strata[p] = f"{r['LABEL']}|{r[k_medan]}"
        info[p] = r
    tulis(f"Subjek kohort: {len(kohort)} | dikeluarkan (QC): {len(buang)} | "
          f"tanpa file irisan lengkap: {hilang} | dipakai: {len(subjek)}")
    tulis("Strata (label x medan): " + ", ".join(f"{k}={v}" for k, v in sorted(Counter(strata.values()).items())))

    folds_uji = bagi_strata(subjek, strata, a.k, a.seed)
    hasil = {"seed": a.seed, "k": a.k, "val": a.val, "strata": "LABEL x MEDAN_BL", "folds": []}
    tulis(f"\n{'Fold':<5}{'Latih':>7}{'Val':>6}{'Uji':>6}   pMCI uji   1,5T uji   pMCI latih%")
    for i, uji in enumerate(folds_uji):
        sisa = sorted(set(subjek) - set(uji))
        val, latih = ambil_validasi(sisa, strata, a.val, a.seed + i + 1)
        # cek kebocoran
        assert not (set(latih) & set(val)) and not (set(latih) & set(uji)) and not (set(val) & set(uji)), \
            f"Kebocoran subjek pada fold {i}"
        assert set(latih) | set(val) | set(uji) == set(subjek)
        hasil["folds"].append({"fold": i, "latih": latih, "val": val, "uji": uji})
        pu = sum(info[s]["LABEL"] == "pMCI" for s in uji)
        mu = sum("1.5" in info[s][k_medan] for s in uji)
        pl = 100 * sum(info[s]["LABEL"] == "pMCI" for s in latih) / max(len(latih), 1)
        tulis(f"{i:<5}{len(latih):>7}{len(val):>6}{len(uji):>6}   {pu:>8}   {mu:>8}   {pl:>10.1f}")

    semua_uji = [s for f in hasil["folds"] for s in f["uji"]]
    assert len(semua_uji) == len(set(semua_uji)) == len(subjek), "Setiap subjek harus tepat sekali di data uji"
    tulis("\nCek kebocoran: lulus (tidak ada subjek yang sama di latih/val/uji dalam satu fold; "
          "setiap subjek tepat satu kali menjadi data uji).")
    fase = Counter((f["fold"], info[s]["FASE"]) for f in hasil["folds"] for s in f["uji"])
    for i in range(a.k):
        tulis(f"Fase di uji fold {i}: " + ", ".join(f"{fs}={n}" for (fi, fs), n in sorted(fase.items()) if fi == i))

    target.write_text(json.dumps(hasil, indent=1), encoding="utf-8")
    (out / "ringkasan_fold.txt").write_text("\n".join(_log) + "\n", encoding="utf-8")
    tulis(f"\nTersimpan: {target}")
    print("Hanya ringkasan_fold.txt yang aman dibagikan. folds.json berisi PTID.")


if __name__ == "__main__":
    main()
