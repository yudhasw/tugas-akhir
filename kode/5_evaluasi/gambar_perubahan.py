"""
gambar_perubahan.py

Membuat gambar AGREGAT perubahan otak antara scan baseline dan bulan ke-12,
terpisah untuk kelompok pMCI dan sMCI. Tidak ada citra subjek perorangan:
setiap panel adalah rata-rata seluruh subjek dalam satu kelompok.

Masukan : irisan .npy hasil ekstrak_irisan.py dan kohort.csv
Keluaran: perubahan_bl_m12.png      grafik agregat      [aman untuk TA]
          ringkasan_perubahan.txt   angka agregat       [aman dibagikan]

Contoh:
  conda activate ta
  python3 -I gambar_perubahan.py
  python3 -I gambar_perubahan.py --y -20     # irisan lain (MNI y, -40 sampai -10)
"""
import argparse
import csv
from pathlib import Path

import numpy as np

SESI = ("ses-M000", "ses-M012")
Y_IRISAN = np.linspace(-40, -10, 16)


def pid(ptid):
    return "sub-ADNI" + ptid.replace("_", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kohort", default="/mnt/d/TA/kode/kohort/kohort.csv")
    ap.add_argument("--slices", default="/mnt/d/TA/data/slices")
    ap.add_argument("--out", default="/mnt/d/TA/hasil/evaluasi")
    ap.add_argument("--y", type=float, default=-26.0, help="koordinat MNI y irisan yang ditampilkan")
    a = ap.parse_args()

    k = int(np.argmin(np.abs(Y_IRISAN - a.y)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(a.kohort, newline="", encoding="utf-8") as f:
        kohort = list(csv.DictReader(f))

    hasil, log = {}, []
    for grup in ("pMCI", "sMCI"):
        ptids = [r["PTID"] for r in kohort if r["LABEL"] == grup]
        bl, m12 = [], []
        for p in ptids:
            s0 = np.load(Path(a.slices) / f"{pid(p)}_{SESI[0]}.npy", mmap_mode="r")[k].astype(np.float32)
            s1 = np.load(Path(a.slices) / f"{pid(p)}_{SESI[1]}.npy", mmap_mode="r")[k].astype(np.float32)
            bl.append(s0)
            m12.append(s1)
        bl, m12 = np.stack(bl), np.stack(m12)
        d = m12 - bl
        rata_bl = bl.mean(0)
        hasil[grup] = dict(n=len(ptids), bl=rata_bl, m12=m12.mean(0), d=d.mean(0), ad=np.abs(d).mean(0))
        otak = rata_bl > -1.0  # kira-kira area otak pada citra z-score
        ubah = np.abs(d)[:, otak].mean()
        antar = np.abs(bl - rata_bl)[:, otak].mean()
        log.append(f"{grup}: n={len(ptids)} | rata-rata |bulan12 - baseline| = {ubah:.3f} | "
                   f"rata-rata |baseline - rata-rata kelompok| = {antar:.3f} | rasio = {ubah / antar:.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    batas = max(np.abs(hasil[g]["d"]).max() for g in hasil)
    batas_ad = max(hasil[g]["ad"].max() for g in hasil)
    fig, ax = plt.subplots(2, 4, figsize=(11, 5.6))
    for r, g in enumerate(("pMCI", "sMCI")):
        h = hasil[g]
        ax[r, 0].imshow(h["bl"], cmap="gray", vmin=-2, vmax=3)
        ax[r, 1].imshow(h["m12"], cmap="gray", vmin=-2, vmax=3)
        i2 = ax[r, 2].imshow(h["d"], cmap="RdBu_r", vmin=-batas, vmax=batas)
        i3 = ax[r, 3].imshow(h["ad"], cmap="magma", vmin=0, vmax=batas_ad)
        ax[r, 0].set_ylabel(f"{g} (n={h['n']})", fontsize=10)
        for c in range(4):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    for c, judul in enumerate(("Rata-rata baseline", "Rata-rata bulan ke-12",
                               "Rata-rata (bulan 12 - baseline)", "Rata-rata |bulan 12 - baseline|")):
        ax[0, c].set_title(judul, fontsize=9)
    fig.colorbar(i2, ax=ax[:, 2], shrink=0.7)
    fig.colorbar(i3, ax=ax[:, 3], shrink=0.7)
    fig.suptitle(f"Irisan koronal MNI y = {Y_IRISAN[k]:.0f} mm, intensitas z-score (rata-rata per kelompok)", fontsize=10)
    fig.savefig(out / "perubahan_bl_m12.png", dpi=200, bbox_inches="tight")

    teks = [f"Irisan koronal MNI y = {Y_IRISAN[k]:.0f} mm (indeks {k} dari 16)"] + log + [
        "Rasio < 1: perubahan 12 bulan dalam satu subjek lebih kecil daripada perbedaan antar-subjek."]
    (out / "ringkasan_perubahan.txt").write_text("\n".join(teks) + "\n", encoding="utf-8")
    print("\n".join(teks))
    print(f"Gambar: {out / 'perubahan_bl_m12.png'} (agregat, aman untuk TA)")


if __name__ == "__main__":
    main()
