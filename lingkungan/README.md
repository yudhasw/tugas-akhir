# Lingkungan

| Berkas | Isi |
|---|---|
| `versi_env_ta.txt` | `pip freeze` dan versi Python env `ta` (pelatihan, inferensi, evaluasi) |
| `versi_env_clinica.txt` | Versi Python, ANTs, dcm2niix, dan Clinica env `clinica` (prapemrosesan) |
| `requirements_ta.txt` | Paket utama env `ta` dengan versi terkunci |

Env `clinica` dibuat mengikuti dokumentasi instalasi Clinica 0.12.0. Skrip `qc_montage.py` dan `ekstrak_irisan.py` juga memerlukan `numpy`, `nibabel`, `scipy`, dan `matplotlib` di env tersebut (versinya belum dicatat).
