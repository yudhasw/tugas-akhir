"""
latih.py
========
Melatih M1 (baseline) atau M2 (baseline + bulan 12) per fold, sesuai Bab III.

  - Encoder ViT-B/16 pralatih ImageNet-21k (timm), kepala MLP.
  - Weighted BCE (pos_weight = n_sMCI / n_pMCI dari data latih fold).
  - AdamW, lr encoder 1e-5, lr kepala 1e-4, cosine annealing + warmup 1 epoch.
  - Early stopping pada AUC validasi (patience 10).
  - Mixed precision (bfloat16), gradient checkpointing, akumulasi gradien.
    Batch efektif = --batch x --akum subjek, dibuat SAMA untuk M1 dan M2.
  - Setelah selesai: prediksi deterministik (logit) untuk data validasi dan uji.

Contoh (WSL2, env ta):
  # uji cepat: 1 fold, 2 epoch, sebagian kecil data -> cek memori GPU dan alur
  python latih.py --model m1 --fold 0 --cepat
  # satu fold penuh
  python latih.py --model m1 --fold 0
  # berhenti rapi setelah fold yang sedang berjalan: touch /mnt/d/TA/hasil/BERHENTI
  # semua fold; --lanjut melewati fold yang sudah selesai jika harus diulang
  python latih.py --model m1 --fold semua --batch 4 --akum 4 --lanjut

Alamat bawaan (ubah dengan opsi bila berbeda):
  --kohort /mnt/d/TA/kode/kohort/kohort.csv
  --folds  /mnt/d/TA/kode/kohort/folds.json
  --slices /mnt/d/TA/data/slices
  --keluaran /mnt/d/TA/hasil

Keluaran di <keluaran>/<model>/:
  ckpt_fold{i}.pt              bobot model terbaik                      [RAHASIA? tidak berisi data, tapi besar]
  prediksi_fold{i}.csv         logit val/uji per subjek                  [RAHASIA, berisi PTID]
  log_fold{i}.csv              loss dan AUC per epoch                    [aman]
  ringkasan_latih.txt          AUC per fold, epoch terbaik, memori GPU   [aman dibagikan]
"""

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from ta_data import Batcher, augmentasi, baca_folds, baca_kohort, muat_irisan
from ta_model import NAMA_VIT, ModelKonversi

_log = []


def tulis(t=""):
    print(t, flush=True)
    _log.append(str(t))


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def prediksi(model, X, y, idx, batch, dev, amp):
    model.eval()
    out = []
    for _, xb, _ in Batcher(X, y, idx, batch, acak=False):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            out.append(model(xb.to(dev, non_blocking=True).float()).float().cpu())
    return torch.cat(out).numpy()


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def latih_fold(a, fold, X, y, pos_of, dev, out):
    set_seed(a.seed + fold["fold"])
    i = fold["fold"]
    latih = [pos_of[p] for p in fold["latih"]]
    val = [pos_of[p] for p in fold["val"]]
    uji = [pos_of[p] for p in fold["uji"]]
    if a.cepat:
        rng = random.Random(0)
        latih = rng.sample(latih, min(24, len(latih)))
        val = rng.sample(val, min(16, len(val)))
        uji = rng.sample(uji, min(16, len(uji)))
    n_pos = int(y[latih].sum())
    pos_weight = torch.tensor((len(latih) - n_pos) / max(n_pos, 1), device=dev)
    tulis(f"\n=== {a.model.upper()} fold {i}: latih {len(latih)} (pMCI {n_pos}), val {len(val)}, uji {len(uji)}, "
          f"pos_weight {pos_weight.item():.2f}")

    model = ModelKonversi(a.model, nama=a.nama_vit, pralatih=not a.tanpa_pralatih,
                          p_dropout=a.dropout, bekukan_blok=a.bekukan).to(dev)
    opt = torch.optim.AdamW(model.param_groups(a.lr_enc, a.lr_kepala, a.wd))
    langkah_per_epoch = math.ceil(len(latih) / (a.batch * a.akum))
    total = langkah_per_epoch * a.epoch
    warm = langkah_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    amp = dev.type == "cuda"

    terbaik, epoch_terbaik, tunggu, tersimpan = -1.0, -1, 0, False
    ckpt = out / f"ckpt_fold{i}.pt"
    log_path = out / f"log_fold{i}.csv"
    with open(log_path, "w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "loss_latih", "auc_val", "detik"])
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for ep in range(1, a.epoch + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for k, (_, xb, yb) in enumerate(Batcher(X, y, latih, a.batch, acak=True, seed=a.seed * 1000 + ep), 1):
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev).float()
            xb = augmentasi(xb) if not a.tanpa_augmentasi else xb.float()
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                logit = model(xb)
            loss = F.binary_cross_entropy_with_logits(logit.float(), yb, pos_weight=pos_weight)
            (loss / a.akum).backward()
            tot += loss.item() * len(yb)
            n += len(yb)
            if k % a.akum == 0 or k == math.ceil(len(latih) / a.batch):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if ep == 1 and k == 2 and dev.type == "cuda":
                tulis(f"  memori GPU puncak setelah 2 batch: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
        s_val = prediksi(model, X, y, val, a.batch * 2, dev, amp)
        a_val = auc(y[val].numpy(), s_val)
        nilai = a_val if a_val == a_val else -0.5   # NaN (val satu kelas) dianggap buruk
        dt = time.time() - t0
        with open(log_path, "a", newline="") as fh:
            csv.writer(fh).writerow([ep, f"{tot / n:.4f}", f"{a_val:.4f}", f"{dt:.0f}"])
        tanda = ""
        if nilai > terbaik or not tersimpan:
            terbaik, epoch_terbaik, tunggu, tersimpan = nilai, ep, 0, True
            torch.save(model.state_dict(), ckpt)
            tanda = "  *"
        else:
            tunggu += 1
        print(f"  epoch {ep:3d}  loss {tot / n:.4f}  AUC val {a_val:.4f}  ({dt:.0f} detik){tanda}", flush=True)
        if tunggu >= a.patience:
            print(f"  early stopping di epoch {ep}")
            break

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    s_val = prediksi(model, X, y, val, a.batch * 2, dev, amp)
    s_uji = prediksi(model, X, y, uji, a.batch * 2, dev, amp)
    with open(out / f"prediksi_fold{i}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["PTID", "BAGIAN", "LABEL", "LOGIT"])
        for bag, idx, s in (("val", val, s_val), ("uji", uji, s_uji)):
            for j, sc in zip(idx, s):
                w.writerow([pos_of_rev[j], bag, int(y[j]), f"{sc:.6f}"])
    a_uji = auc(y[uji].numpy(), s_uji)
    mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
    tulis(f"  fold {i}: epoch terbaik {epoch_terbaik}, AUC val {terbaik:.4f}, AUC uji {a_uji:.4f}, "
          f"memori GPU puncak {mem:.2f} GB")
    return a_uji


pos_of_rev = {}


def main():
    ap = argparse.ArgumentParser(description="Latih M1/M2 per fold.")
    ap.add_argument("--model", choices=["m1", "m2"], required=True)
    ap.add_argument("--fold", default="0", help="nomor fold (0-4) atau 'semua'")
    ap.add_argument("--kohort", default="/mnt/d/TA/kode/kohort/kohort.csv")
    ap.add_argument("--folds", default="/mnt/d/TA/kode/kohort/folds.json")
    ap.add_argument("--slices", default="/mnt/d/TA/data/slices")
    ap.add_argument("--keluaran", default="/mnt/d/TA/hasil")
    ap.add_argument("--epoch", type=int, default=50)
    ap.add_argument("--batch", type=int, default=2, help="subjek per langkah maju")
    ap.add_argument("--akum", type=int, default=8, help="akumulasi gradien; batch efektif = batch x akum")
    ap.add_argument("--lr-enc", type=float, default=1e-5)
    ap.add_argument("--lr-kepala", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bekukan", type=int, default=0, help="jumlah blok awal ViT yang dibekukan")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nama-vit", default=NAMA_VIT)
    ap.add_argument("--tanpa-pralatih", action="store_true", help="hanya untuk uji kode")
    ap.add_argument("--tanpa-augmentasi", action="store_true")
    ap.add_argument("--cepat", action="store_true", help="uji alur: 2 epoch, sebagian kecil data")
    ap.add_argument("--lanjut", action="store_true",
                    help="lewati fold yang sudah punya prediksi_fold{i}.csv (melanjutkan setelah terputus)")
    a = ap.parse_args()
    if a.cepat:
        a.epoch = 2
        a.patience = 99

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        tulis("PERINGATAN: GPU tidak terdeteksi, pelatihan berjalan di CPU (sangat lambat).")
    else:
        tulis(f"GPU: {torch.cuda.get_device_name(0)}")

    kohort = baca_kohort(a.kohort)
    folds = baca_folds(a.folds)
    ptids = sorted({p for f in folds["folds"] for bag in ("latih", "val", "uji") for p in f[bag]})
    pos_of = {p: i for i, p in enumerate(ptids)}
    pos_of_rev.update({i: p for p, i in pos_of.items()})
    y = torch.tensor([1 if kohort[p]["LABEL"] == "pMCI" else 0 for p in ptids])
    tulis(f"Subjek: {len(ptids)} (pMCI {int(y.sum())}, sMCI {len(ptids) - int(y.sum())}) | memuat irisan ...")
    t0 = time.time()
    X = muat_irisan(ptids, a.slices)
    if dev.type == "cuda":
        X = X.pin_memory()
    tulis(f"Irisan dimuat: {tuple(X.shape)} dalam {time.time() - t0:.0f} detik")
    tulis(f"Konfigurasi: model {a.model}, ViT {a.nama_vit}, epoch maks {a.epoch}, batch {a.batch} x akum {a.akum} "
          f"= {a.batch * a.akum} subjek, lr {a.lr_enc}/{a.lr_kepala}, wd {a.wd}, dropout {a.dropout}, "
          f"patience {a.patience}, bekukan {a.bekukan}, seed {a.seed}, augmentasi {not a.tanpa_augmentasi}")

    out = Path(a.keluaran) / (a.model + ("_cepat" if a.cepat else ""))
    out.mkdir(parents=True, exist_ok=True)
    daftar = range(folds["k"]) if a.fold == "semua" else [int(a.fold)]
    hasil = []
    tanda_berhenti = Path(a.keluaran) / "BERHENTI"
    ringkasan = out / "ringkasan_latih.txt"

    def simpan_log():
        # ditulis setelah setiap fold, supaya tidak hilang jika proses terhenti
        with open(ringkasan, "a", encoding="utf-8") as fh:
            fh.write("\n".join(_log) + "\n")
        _log.clear()

    for i in daftar:
        if tanda_berhenti.exists():
            tulis(f"File {tanda_berhenti} ditemukan: berhenti sebelum fold {i}. "
                  "Hapus file itu, lalu jalankan lagi dengan --lanjut.")
            break
        if a.lanjut and (out / f"prediksi_fold{i}.csv").exists():
            tulis(f"Fold {i} sudah selesai sebelumnya, dilewati (--lanjut).")
            continue
        hasil.append(latih_fold(a, folds["folds"][i], X, y, pos_of, dev, out))
        simpan_log()
    if len(hasil) > 1:
        tulis(f"\nAUC uji fold yang dilatih di run ini: {', '.join(f'{h:.3f}' for h in hasil)} "
              f"| rata-rata {np.mean(hasil):.3f}  (rekap semua fold: python rekap_latih.py)")
    _log.append("")
    simpan_log()
    print(f"Ringkasan: {ringkasan} (aman dibagikan). prediksi_fold*.csv berisi PTID.")


if __name__ == "__main__":
    main()
