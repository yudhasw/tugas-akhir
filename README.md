# Evaluasi Tingkat Keyakinan Prediksi Konversi MCI ke Alzheimer dari MRI Longitudinal Menggunakan Vision Transformer

Tugas Akhir S1 Informatika, Fakultas Informatika, Universitas Telkom
Yudha Setiawan Wicaksono (103012300480). Pembimbing: Dr. Untari Novia Wisesty.

> **Data ADNI tidak disertakan.** Sesuai Data Use Agreement ADNI, repositori ini hanya berisi kode, catatan versi, dan hasil agregat. Citra MRI, ADNIMERGE, CSV IDA, daftar subjek, pembagian *fold*, dan prediksi per subjek tidak boleh di-*commit*. Jalankan `./cek_aman.sh` sebelum setiap *commit*.

## Ringkasan penelitian

Penelitian ini memprediksi apakah pasien MCI berkonversi ke Alzheimer dalam 36 bulan (pMCI vs sMCI) dari MRI T1, lalu mengevaluasi **kalibrasi** dan **ketidakpastian** prediksinya.

- **M1**: MRI awal saja. **M2**: MRI awal dan bulan ke-12, dengan representasi `[z_awal ‖ z_12 − z_awal]`.
- *Encoder*: ViT-B/16 `vit_base_patch16_224.augreg_in21k` (timm), 16 irisan koronal per sesi, rata-rata token CLS.
- Varian inferensi: deterministik (DET), *temperature scaling* (TS), dan *Monte Carlo Dropout* (MCD) 30 lintasan pada kepala klasifikasi.
- Evaluasi: AUC, ECE, *Brier score*, NLL, *reliability diagram*, AUROC deteksi kesalahan, AURC, simulasi rujukan, dan *paired bootstrap* 2.000 kali.
- Kohort (agregat): 571 subjek (145 pMCI, 426 sMCI), 1.142 pemindaian, validasi silang 5-*fold* berstrata label × kekuatan medan pada tingkat subjek.

## Struktur repositori

```
ta-konversi-mci-vit/
├── README.md
├── cek_aman.sh                  pemeriksa data per subjek sebelum commit
├── .gitignore
├── lingkungan/                  versi perangkat lunak (Tabel 3.7 naskah)
├── kode/
│   ├── 1_kohort_unduh/          seleksi kohort dari ADNIMERGE dan unduhan IDA
│   ├── 2_bids_prapemrosesan/    DICOM → BIDS, cek integritas, QC Clinica t1-linear
│   ├── 3_irisan_fold/           ekstraksi 16 irisan koronal dan pembagian 5-fold
│   ├── 4_pelatihan_inferensi/   data loader, model, pelatihan, inferensi DET/TS/MCD
│   ├── 5_evaluasi/              metrik, bootstrap, grafik evaluasi, perubahan 12 bulan
│   ├── 6_grafik_laporan/        grafik pendukung Bab III dan IV (angka agregat)
│   └── eksplorasi/              cek kelayakan data longitudinal sebelum kohort final
├── hasil_agregat/               ringkasan_*.txt hasil run (agregat, aman DUA)
├── docs/                        tutorial menjalankan ulang pipeline
└── data/                        kosong di repo; lokasi data lokal
```

## Daftar berkas

| Berkas | Fungsi |
|---|---|
| `kode/1_kohort_unduh/buat_kohort.py` | Seleksi subjek MCI dan pelabelan pMCI/sMCI dari ADNIMERGE dan CSV IDA |
| `kode/1_kohort_unduh/pilih_scan.py` | Pemilihan pemindaian T1 kunjungan awal dan bulan ke-12 per subjek |
| `kode/1_kohort_unduh/siapkan_unduhan.py` | Pembagian daftar subjek untuk Advanced Search IDA |
| `kode/1_kohort_unduh/unduh_ida.ps1` | Menjalankan IDA Downloader berulang dengan pencatatan dan pengulangan |
| `kode/2_bids_prapemrosesan/buat_bids.py` | Konversi DICOM ke NIfTI (dcm2niix) dalam struktur BIDS dan batch Clinica |
| `kode/2_bids_prapemrosesan/cek_integritas.py` | Pemeriksaan jumlah irisan dan keutuhan hasil konversi |
| `kode/2_bids_prapemrosesan/qc_montage.py` | Skor korelasi terhadap templat dan antarkunjungan, serta montase QC |
| `kode/3_irisan_fold/ekstrak_irisan.py` | Normalisasi *z-score* dan ekstraksi 16 irisan koronal (MNI y −40 sampai −10 mm) |
| `kode/3_irisan_fold/buat_fold.py` | Pembagian 5-*fold* berstrata label × kekuatan medan dengan cek kebocoran |
| `kode/4_pelatihan_inferensi/ta_data.py` | Pemuatan irisan, label, *fold*, dan augmentasi |
| `kode/4_pelatihan_inferensi/ta_model.py` | Model M1/M2: ViT-B/16, rata-rata token CLS, kepala klasifikasi |
| `kode/4_pelatihan_inferensi/latih.py` | Pelatihan *weighted BCE*, AdamW, *cosine*, *early stopping* AUC validasi |
| `kode/4_pelatihan_inferensi/rekap_latih.py` | Rekap AUC validasi dan uji per *fold* |
| `kode/4_pelatihan_inferensi/inferensi.py` | Inferensi DET, pencarian suhu TS pada validasi, dan MCD 30 lintasan |
| `kode/5_evaluasi/evaluasi.py` | Metrik, ambang Youden, *paired bootstrap*, uji berpasangan, grafik evaluasi |
| `kode/5_evaluasi/gambar_perubahan.py` | Besar perubahan citra 12 bulan per kelompok |
| `kode/6_grafik_laporan/grafik_bab3.py`, `grafik_bab4.py` | Grafik pendukung naskah dari angka agregat dan templat publik MNI152 |
| `kode/eksplorasi/cek_longitudinal.py` | Perkiraan jumlah subjek layak sebelum kohort final |

## Lingkungan

| Env conda | Dipakai untuk | Versi utama |
|---|---|---|
| `clinica` | Tahap 2–3 | Python 3.10.22, Clinica 0.12.0, ANTs 2.6.5.dev1, dcm2niix v1.0.20260724 |
| `ta` | Tahap 4–6 | Python 3.11.18, PyTorch 2.14.1 (CUDA 12.6), timm 1.0.31, scikit-learn 1.9.1 |

Daftar lengkap ada di `lingkungan/`. Perangkat: WSL2 Ubuntu, GPU NVIDIA GeForce RTX 4050 Laptop 6 GB.

```bash
conda activate ta
pip install -r lingkungan/requirements_ta.txt
```

## Menjalankan

Langkah lengkap, perintah, dan titik rawan ada di [docs/TUTORIAL_MENJALANKAN_ULANG.md](docs/TUTORIAL_MENJALANKAN_ULANG.md). Tutorial itu ditulis untuk folder kerja lokal tempat semua skrip berada di satu folder (`/mnt/d/TA/kode`). Dari repo ini, jalankan skrip dengan path foldernya, misalnya:

```bash
conda activate ta
python kode/4_pelatihan_inferensi/latih.py --model m1 --fold semua --batch 4 --akum 4 --lanjut
python kode/4_pelatihan_inferensi/inferensi.py --model m1
python kode/5_evaluasi/evaluasi.py
```

`latih.py` dan `inferensi.py` mengimpor `ta_data.py` dan `ta_model.py`, sehingga keempatnya harus tetap berada di folder yang sama. Lokasi data bawaan (`/mnt/d/TA/...`) dapat diganti lewat opsi `--kohort`, `--folds`, `--slices`, dan `--hasil`/`--keluaran`.

## Hasil utama (agregat)

| Model | AUC (rata-rata per *fold*) | ECE DET → TS | AUROC deteksi kesalahan (gabungan) |
|---|---|---|---|
| M1 | 0,724 | 0,158 → 0,147 | 0,60–0,66 |
| M2 | 0,724 | 0,161 → 0,135 | 0,67–0,71 |

Rincian lengkap ada di `hasil_agregat/ringkasan_evaluasi.txt`.

## Data

Data diperoleh dari Alzheimer's Disease Neuroimaging Initiative (ADNI) (adni.loni.usc.edu). Akses data memerlukan pendaftaran dan persetujuan Data Use Agreement ADNI. Repositori ini tidak menyediakan dan tidak menggantikan akses tersebut.
