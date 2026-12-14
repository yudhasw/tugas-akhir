"""
ekstrak_irisan.py
=================
Mengambil 16 irisan koronal di sekitar hipokampus dari setiap citra hasil
Clinica t1-linear, lalu menyimpannya sebagai array siap latih.

Langkah per scan (sesuai Bab III proposal, normalisasi pilihan A):
  1. Baca citra *desc-Crop*T1w.nii.gz (ruang MNI152, 1 mm), orientasi RAS.
  2. Normalisasi z-score dari voksel latar depan (> 0), setelah nilai di bawah
     persentil 0,5 dan di atas persentil 99,5 dipotong. Tanpa mask otak.
  3. Ambil 16 irisan koronal pada koordinat MNI y = Y_AWAL ... Y_AKHIR mm
     (bawaan -40 sampai -10 mm, jarak 2 mm). Indeks voksel dihitung dari
     header (affine), jadi sama untuk semua subjek.
  4. Setiap irisan di-pad menjadi persegi, lalu di-resize ke 224 x 224.
  5. Simpan per scan: <participant>_<sesi>.npy, bentuk (16, 224, 224), float16.
     (1 kanal; diulang menjadi 3 kanal saat dimuat untuk ViT.)

Butuh: numpy, nibabel, scipy, matplotlib (umumnya sudah ada di env clinica).

Contoh (WSL2):
  python3 -I ekstrak_irisan.py --caps /mnt/d/TA/data/caps --keluaran /mnt/d/TA/data/slices --cek
  python3 -I ekstrak_irisan.py --caps /mnt/d/TA/data/caps --keluaran /mnt/d/TA/data/slices

  --cek       hanya memproses 3 scan dan membuat gambar periksa (cek_irisan.png)
  --keluarkan file berisi participant_id<TAB>session_id yang dikeluarkan karena QC
  --ulang     tulis ulang file yang sudah ada

Keluaran di folder --keluaran:
  <participant>_<sesi>.npy    irisan per scan                [RAHASIA, data MRI]
  indeks_irisan.csv           daftar file per scan           [RAHASIA]
  cek_irisan.png              gambar periksa 3 scan          [RAHASIA, jangan diunggah]
  ringkasan_irisan.txt        angka agregat                  [aman dibagikan]
"""

import argparse
import csv
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

try:
    import nibabel as nib
    from scipy.ndimage import zoom
except ImportError as e:
    sys.exit(f"Pustaka belum terpasang ({e.name}). Jalankan: pip install nibabel scipy")

UKURAN = 224
_log = []


def tulis(t=""):
    print(t)
    _log.append(str(t))


def cari_citra(caps):
    semua = sorted(Path(caps).glob("subjects/sub-*/ses-*/t1_linear/*.nii.gz"))
    return [p for p in semua if "Crop" in p.name and "T1w" in p.name]


def normalisasi(v):
    fg = v[v > 0]
    if fg.size == 0:
        raise ValueError("citra kosong")
    lo, hi = np.percentile(fg, [0.5, 99.5])
    v = np.clip(v, lo, hi)
    fgc = v[v > lo] if (v > lo).any() else v
    mu, sd = float(fgc.mean()), float(fgc.std())
    return (v - mu) / (sd + 1e-6), mu, sd


def indeks_koronal(affine, y_mm):
    """Indeks voksel sumbu-y (RAS) untuk koordinat MNI y tertentu (x=0, z=-15)."""
    inv = np.linalg.inv(affine)
    idx = [int(round((inv @ np.array([0.0, y, -15.0, 1.0]))[1])) for y in y_mm]
    return idx


def ke_persegi(sl):
    h, w = sl.shape
    n = max(h, w)
    out = np.full((n, n), sl.min(), dtype=np.float32)
    out[(n - h) // 2:(n - h) // 2 + h, (n - w) // 2:(n - w) // 2 + w] = sl
    return zoom(out, UKURAN / n, order=1)[:UKURAN, :UKURAN]


def ekstrak(f, y_mm):
    img = nib.as_closest_canonical(nib.load(str(f)))
    v = np.asarray(img.dataobj, dtype=np.float32)
    vn, mu, sd = normalisasi(v)
    idx = indeks_koronal(img.affine, y_mm)
    if min(idx) < 0 or max(idx) >= v.shape[1]:
        raise ValueError(f"indeks irisan {min(idx)}..{max(idx)} di luar volume (sumbu y = {v.shape[1]})")
    # irisan koronal: (x, z) -> diputar agar atas kepala di atas
    sl = np.stack([ke_persegi(np.rot90(vn[:, j, :])) for j in idx])
    return sl.astype(np.float16), idx, v.shape, mu, sd


def main():
    ap = argparse.ArgumentParser(description="Ekstraksi 16 irisan koronal hipokampus dari hasil t1-linear.")
    ap.add_argument("--caps", required=True)
    ap.add_argument("--keluaran", required=True)
    ap.add_argument("--y-awal", type=float, default=-40.0, help="koordinat MNI y irisan pertama (mm)")
    ap.add_argument("--y-akhir", type=float, default=-10.0, help="koordinat MNI y irisan terakhir (mm)")
    ap.add_argument("--jumlah", type=int, default=16)
    ap.add_argument("--keluarkan", default=None)
    ap.add_argument("--cek", action="store_true")
    ap.add_argument("--ulang", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.keluaran).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    y_mm = list(np.linspace(a.y_awal, a.y_akhir, a.jumlah))

    files = cari_citra(Path(a.caps).expanduser())
    if not files:
        sys.exit("Tidak ada citra *Crop*T1w.nii.gz di folder CAPS.")
    buang = set()
    if a.keluarkan:
        for baris in Path(a.keluarkan).read_text().splitlines():
            bag = baris.strip().split()
            if len(bag) >= 2 and bag[0].startswith("sub-"):
                buang.add((bag[0], bag[1]))

    daftar = []
    for f in files:
        m = re.search(r"(sub-[A-Za-z0-9]+)_(ses-[A-Za-z0-9]+)", f.name)
        if m and (m.group(1), m.group(2)) not in buang:
            daftar.append((m.group(1), m.group(2), f))
    tulis(f"Citra t1-linear: {len(files)} | dikeluarkan karena QC: {len(files) - len(daftar)} | diproses: {len(daftar)}")
    tulis(f"Irisan koronal: {a.jumlah} irisan, MNI y = {a.y_awal:.0f} sampai {a.y_akhir:.0f} mm "
          f"(jarak {abs(y_mm[1] - y_mm[0]):.1f} mm), ukuran {UKURAN}x{UKURAN}")

    try:
        h0 = nib.as_closest_canonical(nib.load(str(daftar[0][2])))
        idx0 = indeks_koronal(h0.affine, y_mm)
        tulis(f"Indeks voksel irisan dari header (sumbu y): {idx0[0]}..{idx0[-1]} dari {h0.shape[1]}")
    except Exception as e:
        tulis(f"Header citra pertama tidak terbaca: {e}")

    if a.cek:
        random.seed(a.seed)
        daftar = random.sample(daftar, min(3, len(daftar)))

    hasil, gagal, bentuk, idx_set = [], [], Counter(), Counter()
    contoh = []
    for i, (sub, ses, f) in enumerate(daftar, 1):
        tujuan = out / f"{sub}_{ses}.npy"
        if tujuan.exists() and not a.ulang and not a.cek:
            hasil.append((sub, ses, tujuan.name, "sudah ada"))
            continue
        try:
            sl, idx, shp, mu, sd = ekstrak(f, y_mm)
        except Exception as e:
            gagal.append((sub, ses, str(e)[:120]))
            continue
        bentuk[shp] += 1
        idx_set[tuple(idx)] += 1
        np.save(tujuan, sl)
        hasil.append((sub, ses, tujuan.name, "baru"))
        if len(contoh) < 3:
            contoh.append(sl)
        if i % 100 == 0:
            print(f"  ... {i}/{len(daftar)} scan")

    with open(out / "indeks_irisan.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["PARTICIPANT_ID", "SESI", "FILE", "STATUS"])
        w.writerows(hasil)
        for sub, ses, e in gagal:
            w.writerow([sub, ses, "", "gagal: " + e])

    st = Counter(s for *_, s in hasil)
    tulis(f"Berhasil: {len(hasil)} (" + ", ".join(f"{k}={v}" for k, v in st.items()) + f") | gagal: {len(gagal)}")
    if bentuk:
        tulis("Ukuran volume masukan: " + ", ".join(f"{'x'.join(map(str, k))} ({v})" for k, v in bentuk.items()))
    if idx_set:
        tulis("Indeks voksel irisan (sumbu y): " + "; ".join(
            f"{k[0]}..{k[-1]} ({v} scan)" for k, v in idx_set.most_common(3)))
        if len(idx_set) > 1:
            tulis("PERINGATAN: indeks irisan tidak sama untuk semua scan (header berbeda). Periksa sebelum melatih.")
    for sub, ses, e in gagal[:5]:
        tulis(f"  gagal: {e}")
    tulis(f"Ukuran per file: {a.jumlah}x{UKURAN}x{UKURAN} float16 (sekitar "
          f"{a.jumlah * UKURAN * UKURAN * 2 / 1e6:.1f} MB)")

    if not a.cek:
        (out / "ringkasan_irisan.txt").write_text("\n".join(_log) + "\n", encoding="utf-8")
        print(f"Ringkasan: {out / 'ringkasan_irisan.txt'}")
    if contoh and a.cek:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(len(contoh), a.jumlah, figsize=(a.jumlah * 1.1, len(contoh) * 1.3),
                                     facecolor="black")
            axes = np.atleast_2d(axes)
            for r, sl in enumerate(contoh):
                for k in range(a.jumlah):
                    axes[r, k].imshow(sl[k].astype(np.float32), cmap="gray", vmin=-2, vmax=3)
                    axes[r, k].axis("off")
                    if r == 0:
                        axes[r, k].set_title(f"y={y_mm[k]:.0f}", color="white", fontsize=7)
            fig.suptitle("Cek irisan: hipokampus harus terlihat di bagian bawah-tengah kiri dan kanan",
                         color="white", fontsize=9)
            fig.tight_layout()
            try:
                fig.savefig(out / "cek_irisan.png", dpi=110, facecolor="black")
                print(f"Gambar periksa: {out / 'cek_irisan.png'}")
            except OSError as e:
                print(f"Gambar periksa gagal disimpan ({e}). Tutup cek_irisan.png bila sedang terbuka, lalu ulangi.")
            plt.close(fig)
        except ImportError:
            tulis("matplotlib tidak ada; gambar periksa dilewati.")

    print("Hanya ringkasan_irisan.txt yang aman dibagikan.")


if __name__ == "__main__":
    main()
