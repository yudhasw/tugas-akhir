"""
qc_montage.py
=============
Pemeriksaan kualitas (QC) cepat untuk seluruh hasil Clinica t1-linear.

Yang dilakukan:
  1. Mencari semua citra hasil t1-linear (*Crop*T1w.nii.gz) di folder CAPS.
  2. Membuat "templat rata-rata" dari seluruh citra, lalu menghitung korelasi
     setiap citra dengan templat itu. Citra yang registrasinya gagal, terbalik,
     terpotong, atau penuh artefak biasanya punya korelasi rendah.
  3. Menghitung korelasi antara scan baseline dan bulan 12 subjek yang sama.
  4. Membuat halaman montase (PNG): tiga irisan tengah (sagital, koronal, aksial)
     per scan, DIURUTKAN dari yang paling mencurigakan. Cukup periksa halaman awal.

Tile di montase hanya diberi nomor urut (tanpa PTID). Nomor itu dicocokkan
dengan qc_indeks.csv bila ada scan yang perlu dibuka di ITK-SNAP.

Butuh: numpy, nibabel, matplotlib (umumnya sudah ada di env clinica;
jika belum: pip install nibabel matplotlib).

Contoh (WSL2):
  python3 -I qc_montage.py --caps /mnt/d/TA/data/caps
  python3 -I qc_montage.py --caps /mnt/d/TA/data/caps --per-halaman 24 --halaman-maks 10

Keluaran (bawaan: <caps>/../qc/):
  ringkasan_qc.txt        angka agregat                          [aman dibagikan]
  qc_indeks.csv           nomor tile -> subjek, sesi, skor        [RAHASIA]
  montase_XX.png          gambar MRI                              [RAHASIA, jangan diunggah]
"""

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    import nibabel as nib
except ImportError:
    sys.exit("nibabel belum terpasang. Jalankan: pip install nibabel")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib belum terpasang. Jalankan: pip install matplotlib")

STRIDE = 4          # downsampling untuk templat dan korelasi
_log = []


def tulis(t=""):
    print(t)
    _log.append(str(t))


def cari_citra(caps):
    semua = sorted(Path(caps).glob("subjects/sub-*/ses-*/t1_linear/*.nii.gz"))
    pilih = [p for p in semua if "Crop" in p.name and "T1w" in p.name]
    return pilih or [p for p in semua if "Crop" in p.name]


def ke_uint8(sl, lo, hi):
    return (np.clip((sl - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def korelasi(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description="QC cepat hasil t1-linear dengan montase dan skor korelasi.")
    ap.add_argument("--caps", required=True)
    ap.add_argument("--keluaran", default=None)
    ap.add_argument("--per-halaman", type=int, default=24)
    ap.add_argument("--halaman-maks", type=int, default=0, help="0 = semua halaman")
    a = ap.parse_args()

    caps = Path(a.caps).expanduser()
    out = Path(a.keluaran).expanduser() if a.keluaran else caps.parent / "qc"
    out.mkdir(parents=True, exist_ok=True)

    files = cari_citra(caps)
    if not files:
        sys.exit(f"Tidak ada citra *Crop*.nii.gz di {caps}/subjects/sub-*/ses-*/t1_linear/. "
                 "Pastikan t1-linear sudah selesai dan alamat --caps benar.")
    tulis(f"Citra t1-linear ditemukan: {len(files)}")

    data, bentuk = [], Counter()
    for i, f in enumerate(files, 1):
        m = re.search(r"(sub-[A-Za-z0-9]+)_(ses-[A-Za-z0-9]+)", f.name)
        sub, ses = (m.group(1), m.group(2)) if m else (f.parts[-4], f.parts[-3])
        try:
            img = nib.as_closest_canonical(nib.load(str(f)))
            v = np.asarray(img.dataobj, dtype=np.float32)
        except Exception as e:  # file rusak
            data.append({"sub": sub, "ses": ses, "file": str(f), "gagal": str(e)[:80]})
            continue
        bentuk[v.shape] += 1
        fg = v[v > 0]
        lo, hi = (np.percentile(fg, [0.5, 99.5]) if fg.size else (0.0, 1.0))
        x, y, z = (s // 2 for s in v.shape)
        sl = [np.rot90(v[x, :, :]), np.rot90(v[:, y, :]), np.rot90(v[:, :, z])]
        kecil = v[::STRIDE, ::STRIDE, ::STRIDE]
        kecil = (kecil - kecil.mean()) / (kecil.std() + 1e-6)
        data.append({"sub": sub, "ses": ses, "file": str(f), "shape": v.shape,
                     "irisan": [ke_uint8(s, lo, hi) for s in sl], "kecil": kecil.astype(np.float16),
                     "persen_isi": float((v > lo).mean())})
        if i % 100 == 0:
            print(f"  ... {i}/{len(files)} citra dibaca")

    ok = [d for d in data if "gagal" not in d]
    gagal = [d for d in data if "gagal" in d]
    if not ok:
        sys.exit("Tidak ada citra yang bisa dibaca.")
    bentuk_utama = bentuk.most_common(1)[0][0]
    sama = [d for d in ok if d["shape"] == bentuk_utama]
    templat = np.mean([d["kecil"].astype(np.float32) for d in sama], axis=0)
    for d in ok:
        d["r_templat"] = korelasi(d["kecil"].astype(np.float32), templat) if d["shape"] == bentuk_utama else 0.0

    per_sub = defaultdict(dict)
    for d in ok:
        per_sub[d["sub"]][d["ses"]] = d
    for sub, ses in per_sub.items():
        if len(ses) == 2:
            s1, s2 = sorted(ses)
            r = korelasi(ses[s1]["kecil"].astype(np.float32), ses[s2]["kecil"].astype(np.float32)) \
                if ses[s1]["shape"] == ses[s2]["shape"] else 0.0
            ses[s1]["r_pasangan"] = ses[s2]["r_pasangan"] = r

    r = np.array([d["r_templat"] for d in ok])
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med))) or 1e-6
    batas = med - max(4 * 1.4826 * mad, 0.03)
    rp = np.array([d.get("r_pasangan", np.nan) for d in ok], dtype=float)
    medp = float(np.nanmedian(rp)) if np.isfinite(rp).any() else 1.0
    madp = float(np.nanmedian(np.abs(rp - medp))) if np.isfinite(rp).any() else 0.0
    batas_p = medp - max(4 * 1.4826 * madp, 0.03)
    for d in ok:
        alasan = []
        if d["shape"] != bentuk_utama:
            alasan.append("ukuran berbeda")
        if d["r_templat"] < batas:
            alasan.append("mirip templat rendah")
        if d.get("r_pasangan", 1.0) < batas_p:
            alasan.append("baseline vs bulan 12 berbeda")
        d["tanda"] = "; ".join(alasan)

    urut = sorted(ok, key=lambda d: (d["tanda"] == "", d["r_templat"]))
    for i, d in enumerate(urut, 1):
        d["no"] = i

    # montase
    n = a.per_halaman
    kol = 4
    hal = (len(urut) + n - 1) // n
    if a.halaman_maks:
        hal = min(hal, a.halaman_maks)
    for h in range(hal):
        isi = urut[h * n:(h + 1) * n]
        baris = (len(isi) + kol - 1) // kol
        fig, axes = plt.subplots(baris, kol * 3, figsize=(kol * 3 * 1.6, baris * 1.9), facecolor="black")
        axes = np.atleast_2d(axes)
        for ax in axes.ravel():
            ax.axis("off")
        for j, d in enumerate(isi):
            rr, cc = divmod(j, kol)
            for k in range(3):
                ax = axes[rr, cc * 3 + k]
                ax.imshow(d["irisan"][k], cmap="gray", vmin=0, vmax=255)
            warna = "red" if d["tanda"] else "white"
            axes[rr, cc * 3 + 1].set_title(f"#{d['no']}  r={d['r_templat']:.3f}  p={d.get('r_pasangan', float('nan')):.3f}", color=warna, fontsize=8)
        fig.suptitle(f"QC t1-linear  halaman {h + 1}/{hal}  (urut: paling mencurigakan dulu; merah = ditandai)",
                     color="white", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out / f"montase_{h + 1:02d}.png", dpi=110, facecolor="black")
        plt.close(fig)

    with open(out / "qc_indeks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["NO", "PARTICIPANT_ID", "SESI", "R_TEMPLAT", "R_PASANGAN", "TANDA", "FILE"])
        for d in urut:
            w.writerow([d["no"], d["sub"], d["ses"], f"{d['r_templat']:.4f}",
                        f"{d.get('r_pasangan', float('nan')):.4f}", d["tanda"], d["file"]])
        for d in gagal:
            w.writerow(["", d["sub"], d["ses"], "", "", "file tidak terbaca: " + d["gagal"], d["file"]])

    tulis(f"Terbaca: {len(ok)} | gagal dibaca: {len(gagal)} | subjek dengan dua sesi: "
          f"{sum(len(s) == 2 for s in per_sub.values())}")
    tulis("Ukuran volume: " + ", ".join(f"{'x'.join(map(str, k))} ({v})" for k, v in bentuk.most_common()))
    q = np.percentile(r, [0, 1, 5, 50])
    tulis(f"Korelasi dengan templat: min {q[0]:.3f}, persentil 1 {q[1]:.3f}, persentil 5 {q[2]:.3f}, median {q[3]:.3f}")
    if np.isfinite(rp).any():
        qp = np.nanpercentile(rp, [0, 5, 50])
        tulis(f"Korelasi baseline vs bulan 12: min {qp[0]:.3f}, persentil 5 {qp[1]:.3f}, median {qp[2]:.3f}")
    tulis(f"Ambang tanda: templat < {batas:.3f}, pasangan < {batas_p:.3f}")
    c = Counter(t for d in ok for t in d["tanda"].split("; ") if t)
    tulis(f"Scan ditandai: {sum(1 for d in ok if d['tanda'])} (" +
          (", ".join(f"{k}={v}" for k, v in c.items()) or "tidak ada") + ")")
    tulis(f"Montase: {hal} halaman di {out}")
    tulis("Langkah: buka montase_01.png dst. sampai tile tampak normal semua; "
          "catat nomor tile yang bermasalah, lalu cocokkan di qc_indeks.csv.")
    (out / "ringkasan_qc.txt").write_text("\n".join(_log) + "\n", encoding="utf-8")
    print("Hanya ringkasan_qc.txt yang aman dibagikan.")


if __name__ == "__main__":
    main()
