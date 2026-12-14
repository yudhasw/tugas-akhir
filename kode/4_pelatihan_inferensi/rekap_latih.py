"""
rekap_latih.py
==============
Merekap hasil pelatihan SEMUA fold langsung dari prediksi_fold*.csv dan log_fold*.csv,
jadi tidak bergantung pada ringkasan_latih.txt (yang bisa tidak lengkap bila run terhenti).

Hanya pustaka bawaan Python.

Contoh:
  python rekap_latih.py --hasil /mnt/d/TA/hasil

Keluaran:
  <hasil>/rekap_latih.txt   angka agregat per fold dan gabungan   [aman dibagikan]
"""
import argparse
import csv
import statistics as st
from pathlib import Path


def auc(y, s):
    """AUROC = statistik Mann-Whitney (peringkat rata-rata untuk nilai seri)."""
    pos = sum(y)
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    urut = sorted(range(len(s)), key=lambda i: s[i])
    rank = [0.0] * len(s)
    i = 0
    while i < len(urut):
        j = i
        while j + 1 < len(urut) and s[urut[j + 1]] == s[urut[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[urut[k]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = sum(r for r, t in zip(rank, y) if t == 1)
    return (r_pos - pos * (pos + 1) / 2) / (pos * neg)


def baca_prediksi(p):
    d = {"val": ([], []), "uji": ([], [])}
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            d[r["BAGIAN"]][0].append(int(r["LABEL"]))
            d[r["BAGIAN"]][1].append(float(r["LOGIT"]))
    return d


def baca_log(p):
    if not p.exists():
        return None
    with open(p, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    nilai = [float(r["auc_val"]) for r in rows]
    nilai = [v if v == v else -0.5 for v in nilai]
    terbaik = max(range(len(nilai)), key=lambda i: nilai[i])   # epoch pertama dengan nilai maksimum
    return {"epoch_terbaik": int(rows[terbaik]["epoch"]), "epoch_jalan": len(rows),
            "detik_per_epoch": st.median(float(r["detik"]) for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hasil", default="/mnt/d/TA/hasil")
    ap.add_argument("--model", nargs="+", default=["m1", "m2"])
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()

    out, uji_semua = [], {}
    for m in a.model:
        folder = Path(a.hasil) / m
        out.append(f"=== {m.upper()} ===")
        out.append(f"{'fold':>4} {'n_val':>5} {'n_uji':>5} {'pMCI_uji':>8} {'AUC_val':>8} {'AUC_uji':>8} "
                   f"{'ep_best':>7} {'ep_run':>6} {'dtk/ep':>6}")
        aucs, ys, ss = [], [], []
        for i in range(a.k):
            p = folder / f"prediksi_fold{i}.csv"
            if not p.exists():
                out.append(f"{i:>4}  (belum ada)")
                continue
            d = baca_prediksi(p)
            av, au = auc(*d["val"]), auc(*d["uji"])
            lg = baca_log(folder / f"log_fold{i}.csv") or {}
            out.append(f"{i:>4} {len(d['val'][0]):>5} {len(d['uji'][0]):>5} {sum(d['uji'][0]):>8} "
                       f"{av:>8.4f} {au:>8.4f} {lg.get('epoch_terbaik', '-'):>7} {lg.get('epoch_jalan', '-'):>6} "
                       f"{lg.get('detik_per_epoch', float('nan')):>6.0f}")
            aucs.append(au)
            ys += d["uji"][0]
            ss += d["uji"][1]
        if len(aucs) >= 2:
            out.append(f"AUC uji per fold: rata-rata {st.mean(aucs):.4f} ± {st.stdev(aucs):.4f} (SD, n={len(aucs)} fold)")
        if ys:
            out.append(f"AUC uji gabungan (pooled, {len(ys)} subjek): {auc(ys, ss):.4f}")
            out.append("  catatan: pooled menggabungkan logit antar-fold yang skalanya bisa berbeda; "
                       "angka utama tetap rata-rata per fold.")
        uji_semua[m] = aucs
        out.append("")

    if len(uji_semua.get("m1", [])) == a.k and len(uji_semua.get("m2", [])) == a.k:
        sel = [b - c for b, c in zip(uji_semua["m2"], uji_semua["m1"])]
        out.append("=== M2 − M1 (AUC uji per fold) ===")
        out.append("  " + ", ".join(f"{v:+.4f}" for v in sel))
        out.append(f"  rata-rata {st.mean(sel):+.4f} | M2 lebih baik di {sum(v > 0 for v in sel)}/{a.k} fold")
        out.append("  uji signifikansi: paired bootstrap di evaluasi.py (bukan dari 5 angka ini).")

    teks = "\n".join(out)
    print(teks)
    (Path(a.hasil) / "rekap_latih.txt").write_text(teks + "\n", encoding="utf-8")
    print(f"\nTersimpan: {Path(a.hasil) / 'rekap_latih.txt'} (aman dibagikan)")


if __name__ == "__main__":
    main()
