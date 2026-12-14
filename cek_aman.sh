#!/usr/bin/env bash
# Jalankan SEBELUM setiap commit/push: ./cek_aman.sh
# Memeriksa file yang akan masuk repo dari pola PTID/Image ID ADNI dan tipe file terlarang.
set -u
masalah=0
file_list=$(git ls-files --cached --others --exclude-standard)

# 1) Tipe file yang tidak boleh ada
terlarang=$(echo "$file_list" | grep -Ei '\.(nii|nii\.gz|dcm|npy|npz|pt|pth|ckpt|csv|tsv|xlsx)$|folds\.json|urls\.txt|ADNIMERGE|qc_indeks|montase_|cek_irisan' || true)
if [ -n "$terlarang" ]; then
  echo "❌ File terlarang akan ikut ter-commit:"; echo "$terlarang"; masalah=1
fi

# 2) Pola PTID ADNI (3 digit _S_ 4 digit), participant BIDS (sub-ADNI...S...), dan Image ID (I + 5-7 digit)
pola='[0-9]{3}_S_[0-9]{4}|sub-ADNI[0-9]{3}S[0-9]{4}|\bI[0-9]{5,7}\b'
for f in $file_list; do
  [ -f "$f" ] || continue
  [ "$f" = "cek_aman.sh" ] && continue
  if grep -IEnq "$pola" "$f"; then
    echo "❌ Pola PTID/Image ID ditemukan di: $f"
    grep -IEn "$pola" "$f" | head -3 | sed 's/[0-9]\{4\}/XXXX/g'
    masalah=1
  fi
done

if [ $masalah -eq 0 ]; then echo "✅ Aman: tidak ada data per subjek yang terdeteksi."; else echo "Perbaiki dulu sebelum commit."; exit 1; fi
