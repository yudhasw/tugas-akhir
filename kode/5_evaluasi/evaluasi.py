"""
evaluasi.py
===========
Evaluasi akhir M1 vs M2 dan varian DET / TS / MCD pada DATA UJI (gabungan 5 fold:
setiap subjek tepat satu kali), sesuai Bab III.

Metrik
  Diskriminasi   AUC (rata-rata per fold = angka utama); sensitivitas, spesifisitas, balanced accuracy
                 pada ambang Youden yang dicari di data VALIDASI setiap fold (sesuai Bab III)
  Kalibrasi      ECE (15 bin lebar sama, kalibrasi P(pMCI)), Brier, NLL, diagram reliabilitas
  Ketidakpastian AUROC deteksi galat (ketidakpastian tinggi = prediksi salah?),
                 kurva risiko-cakupan dan AURC; balanced accuracy saat 10/20/30% kasus paling
                 tidak pasti dirujuk (kurva balanced accuracy terhadap cakupan);
                 rata-rata ketidakpastian per kelas (pMCI / sMCI)
  Statistik      paired bootstrap (bawaan 2000), resampling subjek DI DALAM setiap fold,
                 subjek yang sama untuk semua model/varian -> CI 95% dan p dua sisi
  Perancu        metrik per kekuatan medan (1,5 T / 3 T) dengan CI bootstrap, M2 - M1 per
                 subkelompok dan interaksinya, serta model kendali
                 (hanya kekuatan medan: p = proporsi pMCI di data latih fold dengan medan yang sama)

Catatan
  - TS hanya membagi logit dengan T > 0, jadi tanda logit dan peringkat per fold tidak berubah:
    AUC per fold dan klasifikasi di ambang Youden TS = DET (ambangnya ikut berskala). Yang berubah: kalibrasi.
  - Prediksi salah = salah klasifikasi pada ambang Youden varian itu (dipakai untuk AUROC galat, AURC).
  - Ketidakpastian DET/TS = entropi p (setara |p - 0,5|). MCD: entropi prediktif (ENT) dan MI.

Butuh: numpy, scikit-learn; matplotlib (opsional, untuk grafik).

Contoh (WSL2, env ta):
  python evaluasi.py
  python evaluasi.py --bootstrap 200      # uji cepat

Keluaran di <hasil>/evaluasi/:
  ringkasan_evaluasi.txt     semua tabel (angka agregat)        [aman dibagikan]
  metrik_evaluasi.csv        tabel metrik (agregat)             [aman dibagikan]
  reliabilitas_m1.png, reliabilitas_m2.png, risiko_cakupan.png, bacc_cakupan.png,
  ketidakpastian_benar_salah.png
                             grafik agregat                     [aman dibagikan]
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

EPS = 1e-7
VARIAN = ("DET", "TS", "MCD")
CAKUPAN = (1.0, 0.9, 0.8, 0.7)          # 0, 10, 20, 30% kasus paling tidak pasti dirujuk
UKURAN = (("DET-ENT", "DET", "DET"), ("TS-ENT", "TS", "TS"), ("MCD-ENT", "MCD", "MCD"), ("MCD-MI", "MCD", "MCD-MI"))
_log = []


def tulis(t=""):
    print(t, flush=True)
    _log.append(str(t))


# ------------------------------------------------------------------ metrik dasar
def auc(y, s):
    """AUC lewat statistik Mann-Whitney (peringkat rata-rata untuk nilai sama).
    Hasilnya identik dengan sklearn roc_auc_score, tetapi jauh lebih cepat."""
    y = np.asarray(y) == 1
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_per_fold(y, s, f):
    return float(np.nanmean([auc(y[f == k], s[f == k]) for k in np.unique(f)]))


def ece(p, y, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def nll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def entropi(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def youden(y, p):
    """Ambang yang memaksimalkan sensitivitas + spesifisitas - 1 (indeks Youden)."""
    best_t, best_j = 0.5, -1.0
    for t in np.unique(p):
        pred = p >= t
        j = pred[y == 1].mean() + (~pred[y == 0]).mean() - 1
        if j > best_j:
            best_t, best_j = float(t), j
    return best_t


def bacc(pred, y):
    if not (0 < y.sum() < len(y)):
        return float("nan")
    return float((pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2)


def bacc_cakupan(pred, y, u, cakupan):
    """Balanced accuracy pada proporsi `cakupan` kasus paling yakin (sisanya dirujuk)."""
    o = np.argsort(u, kind="stable")[:max(1, int(round(cakupan * len(u))))]
    return bacc(pred[o], y[o])


def kurva_risiko(salah, ketidakpastian):
    """Urutkan dari paling yakin. Mengembalikan cakupan dan risiko (laju galat yang diterima)."""
    o = np.argsort(ketidakpastian, kind="stable")
    r = np.cumsum(salah[o]) / np.arange(1, len(o) + 1)
    c = np.arange(1, len(o) + 1) / len(o)
    return c, r


def aurc(salah, u):
    return float(kurva_risiko(salah, u)[1].mean())


def risiko_pada(salah, u, cakupan=0.8):
    c, r = kurva_risiko(salah, u)
    return float(r[np.searchsorted(c, cakupan)])


# ------------------------------------------------------------------ data
def baca_inferensi(folder, k):
    rows, val, folds_k = [], [], k
    for i in range(k):
        p = folder / f"inferensi_fold{i}.csv"
        if not p.exists():
            raise SystemExit(f"Tidak ada {p}. Jalankan dulu: python inferensi.py --model {folder.name}")
        with open(p, newline="") as fh:
            semua = list(csv.DictReader(fh))
        rows += [r for r in semua if r["BAGIAN"] == "uji"]
        val += [r for r in semua if r["BAGIAN"] == "val"]
    rows.sort(key=lambda r: r["PTID"])
    g = lambda c, t=float, rr=None: np.array([t(r[c]) for r in (rows if rr is None else rr)])
    d = {"ptid": [r["PTID"] for r in rows], "fold": g("FOLD", int), "y": g("LABEL"),
         "p": {"DET": g("P_DET"), "TS": g("P_TS"), "MCD": g("P_MCD")},
         "u": {"DET": g("ENT_DET"), "TS": g("ENT_TS"), "MCD": g("ENT_MCD"), "MCD-MI": g("MI_MCD")},
         "T": {int(r["FOLD"]): float(r["T"]) for r in rows}}
    # ambang Youden per fold dan varian, dari data VALIDASI fold itu
    fv, yv = g("FOLD", int, val), g("LABEL", float, val)
    kolom_p = {"DET": "P_DET", "TS": "P_TS", "MCD": "P_MCD"}
    d["ambang"] = {v: {} for v in kolom_p}
    d["thr"] = {}
    for v, c in kolom_p.items():
        pv = g(c, float, val)
        for k in range(folds_k):
            d["ambang"][v][k] = youden(yv[fv == k], pv[fv == k])
        d["thr"][v] = np.array([d["ambang"][v][k] for k in d["fold"]])
    return d


def medan_ke_label(v):
    v = str(v).strip().upper().replace(",", ".")
    if v.startswith("1.5") or v.startswith("1,5") or v == "1.5T":
        return "1.5T"
    if v.startswith("3"):
        return "3T"
    try:
        return "1.5T" if float(v.rstrip("T")) < 2 else "3T"
    except ValueError:
        return "?"


def model_kendali(folds, kohort, ptids):
    """p = proporsi pMCI di data latih+val fold, untuk kekuatan medan yang sama dengan subjek."""
    p = {}
    for f in folds["folds"]:
        latih = f["latih"] + f["val"]
        for m in ("1.5T", "3T"):
            sub = [s for s in latih if medan_ke_label(kohort[s]["MEDAN_BL"]) == m]
            prev = np.mean([kohort[s]["LABEL"] == "pMCI" for s in sub]) if sub else 0.5
            for s in f["uji"]:
                if medan_ke_label(kohort[s]["MEDAN_BL"]) == m:
                    p[s] = prev
    return np.array([p[s] for s in ptids])


# ------------------------------------------------------------------ statistik satu sampel
def statistik(D, idx, medan=None):
    """D: dict model -> data. idx: indeks subjek (hasil resampling). Mengembalikan dict datar."""
    out = {}
    for m, d in D.items():
        y, f = d["y"][idx], d["fold"][idx]
        for v in d["p"]:
            p = d["p"][v][idx]
            out[(m, v, "AUC")] = auc_per_fold(y, p, f)
            out[(m, v, "AUC_gab")] = auc(y, p)          # AUC dari prediksi gabungan lintas fold
            out[(m, v, "ECE")] = ece(p, y)
            out[(m, v, "Brier")] = brier(p, y)
            out[(m, v, "NLL")] = nll(p, y)
            if "u" not in d:
                continue
            pred = p >= d["thr"][v][idx]
            out[(m, v, "BAcc")] = bacc(pred, y)
            out[(m, v, "Sens")] = float(pred[y == 1].mean())
            out[(m, v, "Spes")] = float((~pred[y == 0]).mean())
            out[(m, v, "Akurasi")] = float((pred == (y == 1)).mean())
            tp = float((pred & (y == 1)).sum()); fp = float((pred & (y == 0)).sum()); fn = float((~pred & (y == 1)).sum())
            out[(m, v, "F1")] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
            salah = (pred != (y == 1)).astype(float)
            kunci = ["DET"] if v == "DET" else ["TS"] if v == "TS" else ["MCD", "MCD-MI"]
            for ku in kunci:
                u = d["u"][ku][idx]
                nama = v if ku != "MCD-MI" else "MCD-MI"
                out[(m, nama, "AUROC_galat")] = auc(salah, u)
                out[(m, nama, "AURC")] = aurc(salah, u)
                # rata-rata per fold: menghindari efek beda skala logit antar-fold
                out[(m, nama, "AUROC_galat_pf")] = auc_per_fold(salah, u, f)
                for c in CAKUPAN:
                    out[(m, nama, f"BAcc@{int(round(c * 100))}")] = bacc_cakupan(pred, y, u, c)
                out[(m, nama, "U_pMCI")] = float(u[y == 1].mean())
                out[(m, nama, "U_sMCI")] = float(u[y == 0].mean())
    if medan is not None:
        # subkelompok kekuatan medan: varian TS, AUC gabungan di dalam subkelompok
        md = medan[idx]
        for m in ("m1", "m2"):
            y, p = D[m]["y"][idx], D[m]["p"]["TS"][idx]
            for g in ("1.5T", "3T"):
                mk = md == g
                out[(m, f"TS_{g}", "AUC")] = auc(y[mk], p[mk])
                out[(m, f"TS_{g}", "ECE")] = ece(p[mk], y[mk])
                out[(m, f"TS_{g}", "Brier")] = brier(p[mk], y[mk])
    return out


_G = {}


def _kerja(idx):
    return statistik(_G["D"], idx, _G["medan"])


def bootstrap(D, fold, n, seed, medan=None, proses=None):
    """Indeks resampling dibuat berurutan dengan satu RNG (hasil sama persis dengan versi
    satu proses), lalu statistiknya dihitung paralel di beberapa inti CPU."""
    rng = np.random.default_rng(seed)
    per_fold = [np.where(fold == k)[0] for k in np.unique(fold)]
    semua_idx = [np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in per_fold])
                 for _ in range(n)]
    proses = proses or max(1, (os.cpu_count() or 1) - 1)
    print(f"  bootstrap {n} kali di {proses} proses ...", flush=True)
    if proses == 1:
        sampel = [statistik(D, idx, medan) for idx in semua_idx]
    else:
        import multiprocessing as mp
        _G["D"], _G["medan"] = D, medan
        ctx = mp.get_context("fork")
        with ctx.Pool(proses) as pool:
            sampel = pool.map(_kerja, semua_idx, chunksize=max(1, n // (proses * 8)))
    return {k: np.array([s[k] for s in sampel]) for k in sampel[0]}


def ci(arr):
    arr = arr[~np.isnan(arr)]
    return np.percentile(arr, 2.5), np.percentile(arr, 97.5)


def uji_beda(titik, B, ka, kb):
    """Selisih a - b: nilai titik, CI 95% bootstrap, p dua sisi."""
    d = B[ka] - B[kb]
    d = d[~np.isnan(d)]
    lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return titik[ka] - titik[kb], lo, hi, p


# ------------------------------------------------------------------ grafik
def grafik(D, out, bins=15):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        tulis("matplotlib tidak ada: grafik dilewati (pip install matplotlib).")
        return
    warna = {"DET": "#4C72B0", "TS": "#DD8452", "MCD": "#55A868"}
    for m in ("m1", "m2"):
        d = D[m]
        fig, (ax, ah) = plt.subplots(2, 1, figsize=(5, 6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="kalibrasi sempurna")
        for v in ("DET", "TS"):  # RM 1 menilai kalibrasi DET dan TS; MCD dibahas pada RM 2
            p, y = d["p"][v], d["y"]
            idx = np.minimum((p * bins).astype(int), bins - 1)
            xs, ys = [], []
            for b in range(bins):
                mk = idx == b
                if mk.sum() >= 5:
                    xs.append(p[mk].mean())
                    ys.append(y[mk].mean())
            ax.plot(xs, ys, "o-", color=warna[v], label=f"{v} (ECE {ece(p, y):.3f})")
            ah.hist(p, bins=bins, range=(0, 1), histtype="step", color=warna[v])
        ax.set_ylabel("proporsi pMCI sebenarnya")
        ax.set_title(f"Diagram reliabilitas {m.upper()} (data uji, 5 fold)")
        ax.legend(fontsize=8)
        ah.set_xlabel("probabilitas prediksi P(pMCI)")
        ah.set_ylabel("jumlah")
        fig.tight_layout()
        fig.savefig(out / f"reliabilitas_{m}.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for m, gaya in (("m1", "-"), ("m2", "--")):
        d = D[m]
        for v, ku in (("TS", "TS"), ("MCD", "MCD"), ("MCD", "MCD-MI")):
            salah = ((d["p"][v] >= d["thr"][v]) != (d["y"] == 1)).astype(float)
            c, r = kurva_risiko(salah, d["u"][ku])
            ax.plot(c, r, gaya, label=f"{m.upper()} {ku} (AURC {r.mean():.3f})")
    ax.set_xlabel("cakupan (proporsi kasus yang diputuskan model)")
    ax.set_ylabel("risiko (laju galat)")
    ax.set_title("Kurva risiko-cakupan (data uji)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "risiko_cakupan.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    cs = np.linspace(0.5, 1.0, 51)
    for m, gaya in (("m1", "-"), ("m2", "--")):
        d = D[m]
        for nama, v, ku in (("TS-ENT", "TS", "TS"), ("MCD-ENT", "MCD", "MCD"), ("MCD-MI", "MCD", "MCD-MI")):
            pred = d["p"][v] >= d["thr"][v]
            ax.plot(cs * 100, [bacc_cakupan(pred, d["y"], d["u"][ku], c) for c in cs], gaya,
                    label=f"{m.upper()} {nama}")
    ax.set_xlabel("cakupan (%) = 100 - kasus yang dirujuk")
    ax.set_ylabel("balanced accuracy kasus yang diputuskan")
    ax.invert_xaxis()
    ax.set_title("Balanced accuracy terhadap cakupan (data uji)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "bacc_cakupan.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, m in zip(axs, ("m1", "m2")):
        d = D[m]
        salah = (d["p"]["MCD"] >= d["thr"]["MCD"]) != (d["y"] == 1)
        data = [d["u"]["MCD"][~salah], d["u"]["MCD"][salah], d["u"]["MCD-MI"][~salah], d["u"]["MCD-MI"][salah]]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks([1, 2, 3, 4], ["ENT\nbenar", "ENT\nsalah", "MI\nbenar", "MI\nsalah"])
        ax.set_yscale("log")
        ax.set_title(f"{m.upper()} MC Dropout")
    fig.tight_layout()
    fig.savefig(out / "ketidakpastian_benar_salah.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ utama
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hasil", default="/mnt/d/TA/hasil")
    ap.add_argument("--kohort", default="/mnt/d/TA/kode/kohort/kohort.csv")
    ap.add_argument("--folds", default="/mnt/d/TA/kode/kohort/folds.json")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--proses", type=int, default=None, help="jumlah proses CPU (bawaan: semua inti - 1)")
    a = ap.parse_args()

    folds = json.loads(Path(a.folds).read_text(encoding="utf-8"))
    with open(a.kohort, newline="", encoding="utf-8") as fh:
        kohort = {r["PTID"]: r for r in csv.DictReader(fh)}
    D = {m: baca_inferensi(Path(a.hasil) / m, folds["k"]) for m in ("m1", "m2")}
    if D["m1"]["ptid"] != D["m2"]["ptid"]:
        raise SystemExit("Subjek uji M1 dan M2 tidak sama; periksa folds.json dan inferensi.")
    ptids = D["m1"]["ptid"]
    medan = np.array([medan_ke_label(kohort[p]["MEDAN_BL"]) for p in ptids])
    pk = model_kendali(folds, kohort, ptids)
    D["kendali"] = {"y": D["m1"]["y"], "fold": D["m1"]["fold"], "p": {"MEDAN": pk}}
    y, fold = D["m1"]["y"], D["m1"]["fold"]

    out = Path(a.hasil) / "evaluasi"
    out.mkdir(parents=True, exist_ok=True)
    semua = np.arange(len(y))
    titik = statistik(D, semua, medan)

    tulis(f"Data uji gabungan: {len(y)} subjek (pMCI {int(y.sum())}, sMCI {int(len(y) - y.sum())}), "
          f"{len(np.unique(fold))} fold | 1,5 T {int((medan == '1.5T').sum())}, 3 T {int((medan == '3T').sum())}")
    tulis("T per fold  M1: " + ", ".join(f"{D['m1']['T'][k]:.3f}" for k in sorted(D["m1"]["T"])))
    tulis("T per fold  M2: " + ", ".join(f"{D['m2']['T'][k]:.3f}" for k in sorted(D["m2"]["T"])))
    tulis(f"Paired bootstrap: {a.bootstrap} kali, resampling subjek di dalam setiap fold, seed {a.seed}")
    B = bootstrap(D, fold, a.bootstrap, a.seed, medan, a.proses)

    # --- Tabel 1: metrik utama
    tulis("\n=== Tabel 1. Metrik data uji (nilai [CI 95%]) ===")
    tulis("AUC = rata-rata AUC per fold. ECE/Brier/NLL: makin kecil makin baik.")
    baris_csv = []
    kolom = ("AUC", "ECE", "Brier", "NLL")
    tulis(f"{'model':<8}{'varian':<8}" + "".join(f"{k:>22}" for k in kolom))
    for m, vs in (("m1", VARIAN), ("m2", VARIAN), ("kendali", ("MEDAN",))):
        for v in vs:
            sel = []
            for k in kolom:
                lo, hi = ci(B[(m, v, k)])
                sel.append(f"{titik[(m, v, k)]:.3f} [{lo:.3f}-{hi:.3f}]")
                baris_csv.append([m, v, k, f"{titik[(m, v, k)]:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
            tulis(f"{m.upper():<8}{v:<8}" + "".join(f"{s:>22}" for s in sel))
    tulis("Model kendali hanya memakai kekuatan medan; model MRI harus jelas lebih baik darinya.")

    tulis("\n=== Tabel 1b. Klasifikasi pada ambang Youden dari data validasi (nilai [CI 95%]) ===")
    for m in ("m1", "m2"):
        tulis(f"Ambang {m.upper()}: " + " | ".join(
            f"{v} " + ", ".join(f"{D[m]['ambang'][v][k]:.3f}" for k in sorted(D[m]["ambang"][v])) for v in VARIAN))
    tulis(f"{'model':<8}{'varian':<8}" + "".join(f"{k:>22}" for k in ("BAcc", "Sens", "Spes", "Akurasi", "F1")))
    for m in ("m1", "m2"):
        for v in VARIAN:
            sel = []
            for k in ("BAcc", "Sens", "Spes", "Akurasi", "F1"):
                lo, hi = ci(B[(m, v, k)])
                sel.append(f"{titik[(m, v, k)]:.3f} [{lo:.3f}-{hi:.3f}]")
                baris_csv.append([m, v, k, f"{titik[(m, v, k)]:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
            tulis(f"{m.upper():<8}{v:<8}" + "".join(f"{x:>22}" for x in sel))

    # --- Tabel 2: ketidakpastian
    tulis("\n=== Tabel 2. Ketidakpastian dan prediksi selektif (data uji) ===")
    tulis("Galat = salah klasifikasi pada ambang Youden. AUROC_galat: 0,5 = tidak berguna, makin tinggi makin baik.")
    tulis("AURC dan risiko@80%: makin kecil makin baik.")
    tulis(f"{'model':<8}{'ukuran':<10}{'AUROC_galat':>22}{'AURC':>22}{'risiko@80%':>12}")
    for m in ("m1", "m2"):
        d = D[m]
        for nama, v, ku in (("DET-ENT", "DET", "DET"), ("TS-ENT", "TS", "TS"),
                            ("MCD-ENT", "MCD", "MCD"), ("MCD-MI", "MCD", "MCD-MI")):
            kunci = v if ku != "MCD-MI" else "MCD-MI"
            salah = ((d["p"][v] >= d["thr"][v]) != (y == 1)).astype(float)
            sel = []
            for k in ("AUROC_galat", "AURC"):
                lo, hi = ci(B[(m, kunci, k)])
                sel.append(f"{titik[(m, kunci, k)]:.3f} [{lo:.3f}-{hi:.3f}]")
                baris_csv.append([m, nama, k, f"{titik[(m, kunci, k)]:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
            r80 = risiko_pada(salah, d["u"][ku])
            baris_csv.append([m, nama, "risiko@80%", f"{r80:.4f}", "", ""])
            tulis(f"{m.upper():<8}{nama:<10}{sel[0]:>22}{sel[1]:>22}{r80:>12.3f}")
        salah = ((d["p"]["MCD"] >= d["thr"]["MCD"]) != (y == 1))
        tulis(f"{'':<8}laju galat keseluruhan (MCD, ambang Youden): {salah.mean():.3f}")

    # --- Tabel 3: uji beda berpasangan
    tulis("\n=== Tabel 3. Uji beda berpasangan (selisih [CI 95%], p dua sisi) ===")
    uji = []
    for v in VARIAN:
        for k in kolom + ("BAcc",):
            uji.append((f"M2 - M1 | {v} {k}", ("m2", v, k), ("m1", v, k)))
    for m in ("m1", "m2"):
        for v in ("TS", "MCD"):
            for k in (("ECE", "Brier", "NLL") if v == "TS" else kolom):
                uji.append((f"{m.upper()} | {v} - DET {k}", (m, v, k), (m, "DET", k)))
    for m in ("m1", "m2"):
        for v in ("MCD", "MCD-MI"):
            for k in ("AUROC_galat", "AURC"):
                uji.append((f"{m.upper()} | {v} - DET {k}", (m, v, k), (m, "DET", k)))
    for m in ("m1", "m2"):
        for k in ("AUROC_galat", "AURC", "AUROC_galat_pf"):
            uji.append((f"{m.upper()} | TS - DET {k}", (m, "TS", k), (m, "DET", k)))
    for v in ("DET", "TS", "MCD", "MCD-MI"):
        for k in ("AUROC_galat", "AURC", "AUROC_galat_pf"):
            uji.append((f"M2 - M1 | {v} {k}", ("m2", v, k), ("m1", v, k)))
    for v in VARIAN:
        uji.append((f"M2 - M1 | {v} AUC_gab", ("m2", v, "AUC_gab"), ("m1", v, "AUC_gab")))
    for m in ("m1", "m2"):
        uji.append((f"{m.upper()} TS - kendali | AUC", (m, "TS", "AUC"), ("kendali", "MEDAN", "AUC")))
    for nama, ka, kb in uji:
        dlt, lo, hi, p = uji_beda(titik, B, ka, kb)
        tanda = " *" if p < 0.05 else ""
        p_teks = f"p<{1 / a.bootstrap:.3g}" if p == 0 else f"p={p:.3f}"
        tulis(f"{nama:<36}{dlt:+.4f} [{lo:+.4f}, {hi:+.4f}]  {p_teks}{tanda}")
        baris_csv.append(["beda", nama, "selisih", f"{dlt:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{p:.4f}"])
    tulis("* p < 0,05. Ada banyak uji: tafsirkan bersama besar selisih dan CI, bukan p saja.")
    tulis(f"Jumlah uji di Tabel 3: {len(uji)}; batas Bonferroni 0,05/{len(uji)} = {0.05 / len(uji):.5f}.")

    # --- Tabel 4: per kekuatan medan, dengan CI
    tulis("\n=== Tabel 4. Per kekuatan medan (varian TS; AUC gabungan di dalam subkelompok; nilai [CI 95%]) ===")
    tulis(f"{'model':<8}{'medan':<7}{'n':>5}{'pMCI':>6}{'%pMCI':>7}{'AUC':>22}{'ECE':>22}{'Brier':>22}")
    for m in ("m1", "m2"):
        for g in ("1.5T", "3T"):
            mk = medan == g
            sel = []
            for k in ("AUC", "ECE", "Brier"):
                kunci = (m, f"TS_{g}", k)
                lo, hi = ci(B[kunci])
                sel.append(f"{titik[kunci]:.3f} [{lo:.3f}-{hi:.3f}]")
                baris_csv.append([m, f"TS_{g}", k, f"{titik[kunci]:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
            tulis(f"{m.upper():<8}{g:<7}{mk.sum():>5}{int(y[mk].sum()):>6}{y[mk].mean() * 100:>6.0f}%"
                  + "".join(f"{x:>22}" for x in sel))
    tulis("AUC 0,5 = tidak lebih baik dari acak. Di dalam satu subkelompok, kekuatan medan tidak bisa membantu,")
    tulis("jadi AUC subkelompok tidak berasal dari perbedaan kekuatan medan (perancu fase ADNI masih mungkin).")
    tulis("AUC subkelompok dihitung dari prediksi gabungan: bandingkan dengan AUC_gab di Tabel 8, bukan AUC per fold.")
    tulis("Proporsi pMCI berbeda antar-subkelompok, jadi Brier antar-subkelompok tidak bisa dibandingkan langsung.")

    # --- Tabel 5: uji beda per kekuatan medan
    tulis("\n=== Tabel 5. Uji beda per kekuatan medan (varian TS; selisih [CI 95%], p dua sisi) ===")
    uji5 = []
    for g in ("1.5T", "3T"):
        for k in ("AUC", "ECE", "Brier"):
            uji5.append((f"M2 - M1 | {g} {k}", ("m2", f"TS_{g}", k), ("m1", f"TS_{g}", k)))
    for m in ("m1", "m2"):
        uji5.append((f"{m.upper()} | AUC 1.5T - 3T", (m, "TS_1.5T", "AUC"), (m, "TS_3T", "AUC")))
    for nama, ka, kb in uji5:
        dlt, lo, hi, p = uji_beda(titik, B, ka, kb)
        p_teks = f"p<{1 / a.bootstrap:.3g}" if p == 0 else f"p={p:.3f}"
        tulis(f"{nama:<36}{dlt:+.4f} [{lo:+.4f}, {hi:+.4f}]  {p_teks}{' *' if p < 0.05 else ''}")
        baris_csv.append(["beda", nama, "selisih", f"{dlt:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{p:.4f}"])
    # selisih-dalam-selisih: apakah keunggulan M2 berbeda antar-kekuatan medan?
    dd_titik = ((titik[("m2", "TS_1.5T", "AUC")] - titik[("m1", "TS_1.5T", "AUC")])
                - (titik[("m2", "TS_3T", "AUC")] - titik[("m1", "TS_3T", "AUC")]))
    dd = ((B[("m2", "TS_1.5T", "AUC")] - B[("m1", "TS_1.5T", "AUC")])
          - (B[("m2", "TS_3T", "AUC")] - B[("m1", "TS_3T", "AUC")]))
    dd = dd[~np.isnan(dd)]
    lo, hi = np.percentile(dd, 2.5), np.percentile(dd, 97.5)
    p = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
    p_teks = f"p<{1 / a.bootstrap:.3g}" if p == 0 else f"p={p:.3f}"
    tulis(f"{'Interaksi M2-M1 x medan | AUC':<36}{dd_titik:+.4f} [{lo:+.4f}, {hi:+.4f}]  {p_teks}"
          f"{' *' if p < 0.05 else ''}")
    baris_csv.append(["beda", "Interaksi M2-M1 x medan AUC", "selisih", f"{dd_titik:.4f}", f"{lo:.4f}", f"{hi:.4f}",
                      f"{p:.4f}"])
    tulis("Interaksi = (M2-M1 di 1,5 T) - (M2-M1 di 3 T): apakah keunggulan M2 berbeda antar-medan.")
    tulis(f"Analisis eksploratif; subkelompok kecil (pMCI {int(y[medan == '1.5T'].sum())} dan "
          f"{int(y[medan == '3T'].sum())}), jadi CI lebar adalah hal yang wajar.")

    # --- Tabel 6: rujukan (balanced accuracy terhadap cakupan)
    tulis("\n=== Tabel 6. Balanced accuracy saat kasus paling tidak pasti dirujuk (nilai [CI 95%]) ===")
    tulis(f"{'model':<8}{'ukuran':<10}" + "".join(f"{f'rujuk {100 - int(round(c * 100))}%':>22}" for c in CAKUPAN))
    for m in ("m1", "m2"):
        for nama, v, ku in UKURAN:
            kunci = v if ku != "MCD-MI" else "MCD-MI"
            sel = []
            for c in CAKUPAN:
                kk = (m, kunci, f"BAcc@{int(round(c * 100))}")
                lo, hi = ci(B[kk])
                sel.append(f"{titik[kk]:.3f} [{lo:.3f}-{hi:.3f}]")
                baris_csv.append([m, nama, kk[2], f"{titik[kk]:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
            tulis(f"{m.upper():<8}{nama:<10}" + "".join(f"{x:>22}" for x in sel))
    tulis("rujuk 0% = semua kasus diputuskan model. Kurva lengkap 0-50%: bacc_cakupan.png.")
    uji6 = []
    for m in ("m1", "m2"):
        for kunci in ("DET", "TS", "MCD", "MCD-MI"):
            uji6.append((f"{m.upper()} | {kunci} rujuk20% - rujuk0% BAcc", (m, kunci, "BAcc@80"), (m, kunci, "BAcc@100")))
    for kunci in ("DET", "TS", "MCD", "MCD-MI"):
        uji6.append((f"M2 - M1 | {kunci} BAcc rujuk20%", ("m2", kunci, "BAcc@80"), ("m1", kunci, "BAcc@80")))
    for nama, ka, kb in uji6:
        dlt, lo, hi, p = uji_beda(titik, B, ka, kb)
        p_teks = f"p<{1 / a.bootstrap:.3g}" if p == 0 else f"p={p:.3f}"
        tulis(f"{nama:<40}{dlt:+.4f} [{lo:+.4f}, {hi:+.4f}]  {p_teks}{' *' if p < 0.05 else ''}")
        baris_csv.append(["beda", nama, "selisih", f"{dlt:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{p:.4f}"])

    # --- Tabel 7: ketidakpastian rata-rata per kelas
    tulis("\n=== Tabel 7. Rata-rata ketidakpastian per kelas (nats; nilai [CI 95%]) ===")
    tulis(f"{'model':<8}{'ukuran':<10}{'pMCI':>26}{'sMCI':>26}")
    for m in ("m1", "m2"):
        for nama, v, ku in UKURAN[1:]:
            kunci = v if ku != "MCD-MI" else "MCD-MI"
            sel = []
            for k in ("U_pMCI", "U_sMCI"):
                lo, hi = ci(B[(m, kunci, k)])
                sel.append(f"{titik[(m, kunci, k)]:.4f} [{lo:.4f}-{hi:.4f}]")
                baris_csv.append([m, nama, k, f"{titik[(m, kunci, k)]:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
            tulis(f"{m.upper():<8}{nama:<10}" + "".join(f"{x:>26}" for x in sel))
    for kunci in ("TS", "MCD", "MCD-MI"):
        for k in ("U_pMCI", "U_sMCI"):
            dlt, lo, hi, p = uji_beda(titik, B, ("m2", kunci, k), ("m1", kunci, k))
            p_teks = f"p<{1 / a.bootstrap:.3g}" if p == 0 else f"p={p:.3f}"
            tulis(f"{f'M2 - M1 | {kunci} {k}':<40}{dlt:+.4f} [{lo:+.4f}, {hi:+.4f}]  {p_teks}{' *' if p < 0.05 else ''}")
            baris_csv.append(["beda", f"M2 - M1 | {kunci} {k}", "selisih", f"{dlt:.4f}", f"{lo:.4f}", f"{hi:.4f}",
                              f"{p:.4f}"])
    tulis("Entropi TS bergantung pada T, jadi perbandingan antar-model paling adil untuk MCD-MI dan MCD-ENT.")

    # --- Tabel 8: estimator gabungan vs per fold
    tulis("\n=== Tabel 8. AUC dan AUROC galat: rata-rata per fold vs prediksi gabungan (nilai [CI 95%]) ===")
    tulis("AUC per fold = angka utama; AUC gabungan = pembanding sepadan untuk AUC per kekuatan medan (Tabel 4).")
    for m in ("m1", "m2"):
        for v in VARIAN:
            sel = []
            for k in ("AUC", "AUC_gab"):
                lo, hi = ci(B[(m, v, k)])
                sel.append(f"{k} {titik[(m, v, k)]:.3f} [{lo:.3f}-{hi:.3f}]")
                baris_csv.append([m, v, k, f"{titik[(m, v, k)]:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
            tulis(f"{m.upper():<8}{v:<8}" + "   ".join(sel))
    for m in ("m1", "m2"):
        for nama, v, ku in UKURAN:
            kunci = v if ku != "MCD-MI" else "MCD-MI"
            sel = []
            for k in ("AUROC_galat", "AUROC_galat_pf"):
                lo, hi = ci(B[(m, kunci, k)])
                sel.append(f"{k} {titik[(m, kunci, k)]:.3f} [{lo:.3f}-{hi:.3f}]")
                baris_csv.append([m, nama, k, f"{titik[(m, kunci, k)]:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
            tulis(f"{m.upper():<8}{nama:<8}" + "   ".join(sel))
    tulis("Di dalam satu fold, entropi DET dan TS memberi urutan yang sama (keduanya fungsi |logit|),")
    tulis("jadi AUROC_galat_pf DET dan TS seharusnya sama; selisih gabungan berasal dari beda skala antar-fold.")
    # laju galat per varian (untuk membaca AURC)
    for m in ("m1", "m2"):
        d = D[m]
        teks = ", ".join(f"{v} {((d['p'][v] >= d['thr'][v]) != (d['y'] == 1)).mean():.3f}" for v in VARIAN)
        tulis(f"{m.upper()} laju galat per varian: {teks}")

    with open(out / "metrik_evaluasi.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "varian", "metrik", "nilai", "ci_bawah", "ci_atas", "p"])
        w.writerows(baris_csv)
    grafik(D, out)
    (out / "ringkasan_evaluasi.txt").write_text("\n".join(_log) + "\n", encoding="utf-8")
    print(f"\nTersimpan di {out}: ringkasan_evaluasi.txt, metrik_evaluasi.csv, grafik *.png (semua agregat).")


if __name__ == "__main__":
    main()
