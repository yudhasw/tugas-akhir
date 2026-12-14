# hasil_agregat/

Ringkasan hasil yang hanya berisi angka agregat, sehingga aman dibagikan sesuai DUA ADNI.

| Berkas | Asal | Isi |
|---|---|---|
| `ringkasan_bids.txt` | `buat_bids.py` | Jumlah sesi terkonversi dan subjek per fase |
| `ringkasan_irisan.txt` | `ekstrak_irisan.py` | Jumlah citra, posisi irisan, ukuran berkas |
| `ringkasan_fold.txt` | `buat_fold.py` | Jumlah subjek per *fold*, strata, cek kebocoran |
| `rekap_latih.txt` | `rekap_latih.py` | AUC validasi dan uji per *fold* untuk M1 dan M2 |
| `ringkasan_evaluasi.txt` | `evaluasi.py` | Semua metrik, CI 95%, dan uji berpasangan (run 14 Desember 2026) |
| `ringkasan_perubahan.txt` | `gambar_perubahan.py` | Besar perubahan citra 12 bulan per kelompok |

Ringkasan lain (`ringkasan_kohort.txt`, `ringkasan_pilih_scan.txt`, `ringkasan_integritas.txt`, `ringkasan_qc.txt`, `ringkasan_inferensi.txt`, `ringkasan_latih.txt`, `metrik_evaluasi.csv`) dapat disalin dari folder kerja lokal setelah diperiksa tidak memuat PTID atau Image ID. Jangan menyalin `qc_indeks.csv`, montase, atau `cek_irisan.png`.
