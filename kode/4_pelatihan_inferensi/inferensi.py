"""
inferensi.py
============
Menghasilkan tiga varian probabilitas untuk data validasi dan uji setiap fold,
dari checkpoint hasil latih.py (sesuai Bab III, varian inferensi):

  DET  deterministik: satu kali prediksi, dropout mati.
  TS   temperature scaling: p = sigmoid(logit / T). T (satu angka per fold) dicari
       agar NLL di data VALIDASI minimal, lalu dipakai di data uji. AUC tidak berubah.
  MCD  MC Dropout: dropout di kepala tetap aktif, kepala dijalankan N kali (bawaan 30).
       p_MCD = rata-rata N probabilitas.
       ENT = entropi prediktif H(p_MCD)              -> ketidakpastian total
       MI  = H(p_MCD) - rata-rata H(p_t)             -> ketidakpastian model (epistemik)

Encoder dijalankan SEKALI per subjek (dropout hanya ada di kepala), lalu hanya kepala
yang diulang N kali. Karena itu MC Dropout di sini cepat.

Contoh (WSL2, env ta):
  python inferensi.py --model m1
  python inferensi.py --model m2
  python inferensi.py --model m1 --fold 0     # uji satu fold dulu

Alamat bawaan sama dengan latih.py (--kohort, --folds, --slices, --hasil).

Keluaran di <hasil>/<model>/:
  inferensi_fold{i}.csv     probabilitas DET/TS/MCD + ENT/MI per subjek   [RAHASIA, berisi PTID]
  ringkasan_inferensi.txt   T per fold, NLL sebelum/sesudah TS, cek DET    [aman dibagikan]
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

_log = []
EPS = 1e-7


def tulis(t=""):
    print(t, flush=True)
    _log.append(str(t))


# ------------------------------------------------------------------ bagian numerik (numpy saja)
def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-z))


def nll(logit, y):
    """BCE rata-rata (tanpa bobot kelas) = NLL Bernoulli."""
    p = np.clip(sigmoid(logit), EPS, 1 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def cari_suhu(logit_val, y_val, t_min=0.05, t_max=20.0, n=4001):
    """T yang meminimalkan NLL validasi. Pencarian grid log-spaced (deterministik, tanpa scipy)."""
    grid = np.exp(np.linspace(math.log(t_min), math.log(t_max), n))
    nilai = np.array([nll(np.asarray(logit_val) / t, y_val) for t in grid])
    k = int(np.argmin(nilai))
    if k in (0, n - 1):
        tulis(f"  PERINGATAN: T optimum di batas pencarian ({grid[k]:.3f}); periksa logit validasi.")
    return float(grid[k])


def entropi_biner(p):
    """Entropi Bernoulli dalam nats; maksimum ln 2 = 0,693 saat p = 0,5."""
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def ringkas_mc(p_mc):
    """p_mc: (N_lintasan, N_subjek) -> p rata-rata, entropi prediktif, MI, SD."""
    p_mean = p_mc.mean(0)
    ent = entropi_biner(p_mean)
    mi = np.maximum(ent - entropi_biner(p_mc).mean(0), 0.0)
    return p_mean, ent, mi, p_mc.std(0)


def baca_prediksi_latih(path):
    d = {}
    if path.exists():
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                d[(r["PTID"], r["BAGIAN"])] = float(r["LOGIT"])
    return d


# ------------------------------------------------------------------ bagian model (torch)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["m1", "m2"], required=True)
    ap.add_argument("--fold", default="semua", help="nomor fold (0-4) atau 'semua'")
    ap.add_argument("--kohort", default="/mnt/d/TA/kode/kohort/kohort.csv")
    ap.add_argument("--folds", default="/mnt/d/TA/kode/kohort/folds.json")
    ap.add_argument("--slices", default="/mnt/d/TA/data/slices")
    ap.add_argument("--hasil", default="/mnt/d/TA/hasil")
    ap.add_argument("--mc", type=int, default=30, help="jumlah lintasan MC Dropout")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.3, help="harus sama dengan saat latih")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    import torch
    from ta_data import Batcher, baca_folds, baca_kohort, muat_irisan
    from ta_model import ModelKonversi, aktifkan_mc_dropout

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    tulis(f"Perangkat: {torch.cuda.get_device_name(0) if amp else 'CPU (lambat)'}")

    folder = Path(a.hasil) / a.model
    kohort = baca_kohort(a.kohort)
    folds = baca_folds(a.folds)
    daftar = range(folds["k"]) if a.fold == "semua" else [int(a.fold)]

    # hanya subjek val + uji dari fold yang diminta yang dimuat
    perlu = sorted({p for i in daftar for bag in ("val", "uji") for p in folds["folds"][i][bag]})
    pos_of = {p: j for j, p in enumerate(perlu)}
    y_all = torch.tensor([1 if kohort[p]["LABEL"] == "pMCI" else 0 for p in perlu])
    t0 = time.time()
    X = muat_irisan(perlu, a.slices, verbose=False)
    tulis(f"Model {a.model.upper()} | MC Dropout {a.mc} lintasan | irisan {tuple(X.shape)} dimuat "
          f"dalam {time.time() - t0:.0f} detik")
    tulis(f"{'fold':>4} {'T':>6} {'NLLval_DET':>10} {'NLLval_TS':>9} {'NLLuji_DET':>10} {'NLLuji_TS':>9} "
          f"{'ENTuji':>7} {'MIuji':>7} {'cekDET':>7}")

    for i in daftar:
        ckpt = folder / f"ckpt_fold{i}.pt"
        if not ckpt.exists():
            tulis(f"{i:>4}  checkpoint tidak ada, dilewati")
            continue
        fold = folds["folds"][i]
        model = ModelKonversi(a.model, pralatih=False, p_dropout=a.dropout, grad_checkpoint=False).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        model.eval()

        bagian = {}
        for bag in ("val", "uji"):
            idx = [pos_of[p] for p in fold[bag]]
            hs = []
            with torch.no_grad():
                for _, xb, _ in Batcher(X, y_all, idx, a.batch, acak=False):
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                        hs.append(model.representasi(xb.to(dev, non_blocking=True).float()).float())
            h = torch.cat(hs)
            with torch.no_grad():
                model.eval()
                logit_det = model.kepala(h).cpu().numpy()
                aktifkan_mc_dropout(model)
                # dropout memakai generator global; seed per fold agar hasil bisa diulang
                torch.manual_seed(a.seed * 100 + i)
                p_mc = np.stack([torch.sigmoid(model.kepala(h)).cpu().numpy() for _ in range(a.mc)])
                model.eval()
            bagian[bag] = {"ptid": fold[bag], "y": y_all[idx].numpy(), "logit": logit_det, "p_mc": p_mc}

        T = cari_suhu(bagian["val"]["logit"], bagian["val"]["y"])

        # cek: logit DET harus sama (kurang lebih) dengan prediksi_fold{i}.csv dari latih.py
        lama = baca_prediksi_latih(folder / f"prediksi_fold{i}.csv")
        selisih = [abs(lama[(p, bag)] - l) for bag in ("val", "uji")
                   for p, l in zip(bagian[bag]["ptid"], bagian[bag]["logit"]) if (p, bag) in lama]
        cek = max(selisih) if selisih else float("nan")

        with open(folder / f"inferensi_fold{i}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["PTID", "FOLD", "BAGIAN", "LABEL", "LOGIT_DET", "P_DET", "T", "P_TS",
                        "P_MCD", "ENT_MCD", "MI_MCD", "SD_MCD", "ENT_DET", "ENT_TS"])
            for bag in ("val", "uji"):
                b = bagian[bag]
                p_det = sigmoid(b["logit"])
                p_ts = sigmoid(b["logit"] / T)
                p_mcd, ent, mi, sd = ringkas_mc(b["p_mc"])
                b["ent"], b["mi"] = ent, mi
                for k, p in enumerate(b["ptid"]):
                    w.writerow([p, i, bag, int(b["y"][k]), f"{b['logit'][k]:.6f}", f"{p_det[k]:.6f}", f"{T:.4f}",
                                f"{p_ts[k]:.6f}", f"{p_mcd[k]:.6f}", f"{ent[k]:.6f}", f"{mi[k]:.6f}",
                                f"{sd[k]:.6f}", f"{entropi_biner(p_det[k]):.6f}", f"{entropi_biner(p_ts[k]):.6f}"])

        v, u = bagian["val"], bagian["uji"]
        tulis(f"{i:>4} {T:>6.3f} {nll(v['logit'], v['y']):>10.4f} {nll(v['logit'] / T, v['y']):>9.4f} "
              f"{nll(u['logit'], u['y']):>10.4f} {nll(u['logit'] / T, u['y']):>9.4f} "
              f"{u['ent'].mean():>7.4f} {u['mi'].mean():>7.4f} {cek:>7.4f}")
        del model
        if amp:
            torch.cuda.empty_cache()

    tulis("")
    tulis("Keterangan: T > 1 berarti model terlalu yakin (logit diperkecil); T < 1 kurang yakin.")
    tulis("NLLval_TS harus <= NLLval_DET (T dicari di validasi). NLLuji_TS adalah uji yang jujur.")
    tulis("ENT/MI = rata-rata data uji dalam nats (maksimum ENT = 0,693).")
    tulis("cekDET = selisih maksimum logit dengan prediksi_fold*.csv dari latih.py; wajar < 0,05 (efek bf16).")
    with open(folder / "ringkasan_inferensi.txt", "a", encoding="utf-8") as fh:
        fh.write("\n".join(_log) + "\n\n")
    print(f"\nRingkasan: {folder / 'ringkasan_inferensi.txt'} (aman dibagikan). "
          "inferensi_fold*.csv berisi PTID: jangan dibagikan.")


if __name__ == "__main__":
    main()
