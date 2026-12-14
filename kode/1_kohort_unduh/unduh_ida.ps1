<#
unduh_ida.ps1
=============
Menjalankan IDA Downloader untuk banyak URL secara berurutan:
  java -jar <jar> --directory=<folder> --chunks=<N> <URL>

- URL dibaca dari file teks, satu URL per baris (baris kosong dan baris diawali # dilewati).
- URL yang sudah berhasil dicatat di "selesai.txt" dan dilewati saat script dijalankan lagi,
  jadi aman diulang kalau laptop mati atau koneksi putus.
- Setiap URL dicoba ulang sampai -Ulang kali bila gagal.
- Catatan lengkap ditulis ke "log_unduh.txt".
- Setiap URL disimpan di subfolder sendiri (bagian_01, bagian_02, ...), karena Downloader
  memberi nama file yang sama (nama collection) untuk semua URL.

Cara pakai (PowerShell, di folder tempat script ini disimpan):
  powershell -ExecutionPolicy Bypass -File .\unduh_ida.ps1 `
      -Jar "D:\TA\tools\IdaDownloader_XXXX.jar" `
      -Folder "D:\TA\data\adni_raw_zip" `
      -DaftarUrl "D:\TA\tools\urls.txt"

Opsi:
  -Java "C:\Program Files\Java\jdk-21\bin\java.exe"   java.exe Oracle (bawaan: "java" dari PATH)
  -Chunks 10     nilai --chunks untuk Downloader (bawaan 10)
  -Ulang 3       jumlah percobaan per URL (bawaan 3)
  -Jeda 30       detik menunggu sebelum mencoba ulang (bawaan 30)
  -Mulai 5       nomor subfolder pertama (bawaan 1): URL 1 -> bagian_05, URL 2 -> bagian_06, dst.

PENTING: urls.txt berisi tautan unduhan pribadi akunmu. Jangan dibagikan.
#>

param(
    [Parameter(Mandatory = $true)][string]$Jar,
    [Parameter(Mandatory = $true)][string]$Folder,
    [Parameter(Mandatory = $true)][string]$DaftarUrl,
    [string]$Java = "java",
    [int]$Chunks = 10,
    [int]$Ulang = 3,
    [int]$Jeda = 30,
    [int]$Mulai = 1
)

$ErrorActionPreference = "Continue"   # pesan stderr dari java tidak boleh menghentikan script

if (-not (Get-Command $Java -ErrorAction SilentlyContinue)) {
    Write-Host "Java tidak ditemukan: $Java. Pasang Oracle Java, lalu isi -Java dengan alamat java.exe-nya." -ForegroundColor Red
    exit 1
}
# IDA Downloader hanya mau berjalan dengan Java dari Oracle
$versi = (& $Java -XshowSettings:properties -version 2>&1 | Out-String)
if ($versi -notmatch "java\.vendor\s*=\s*Oracle") {
    $vendor = if ($versi -match "java\.vendor\s*=\s*(.+)") { $Matches[1].Trim() } else { "tidak diketahui" }
    Write-Host "Java yang dipakai bukan dari Oracle (vendor: $vendor)." -ForegroundColor Red
    Write-Host "IDA Downloader membutuhkan Oracle Java. Pasang Oracle JDK, lalu jalankan dengan:" -ForegroundColor Red
    Write-Host '  -Java "C:\Program Files\Java\jdk-21\bin\java.exe"' -ForegroundColor Red
    exit 1
}

function UkuranFolder($f) {
    $total = (Get-ChildItem -Path $f -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
    if ($total) { return [int64]$total } else { return [int64]0 }
}
$polaGagal = "(?i)oracle java is required|error|exception|failed|expired|invalid|denied|not found"
if (-not (Test-Path $Jar))       { Write-Host "File jar tidak ditemukan: $Jar" -ForegroundColor Red; exit 1 }
if (-not (Test-Path $DaftarUrl)) { Write-Host "File daftar URL tidak ditemukan: $DaftarUrl" -ForegroundColor Red; exit 1 }
New-Item -ItemType Directory -Force -Path $Folder | Out-Null

$catatanSelesai = Join-Path $Folder "selesai.txt"
$log = Join-Path $Folder "log_unduh.txt"
if (-not (Test-Path $catatanSelesai)) { New-Item -ItemType File -Path $catatanSelesai | Out-Null }

$urls = Get-Content $DaftarUrl | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith("#") }
$sudah = @(Get-Content $catatanSelesai | ForEach-Object { $_.Trim() } | Where-Object { $_ })

function Tulis($teks, $warna = "White") {
    $baris = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $teks
    Write-Host $baris -ForegroundColor $warna
    Add-Content -Path $log -Value $baris
}

Tulis "Mulai: $($urls.Count) URL, $($sudah.Count) sudah selesai sebelumnya."
$gagal = @()
$i = 0
foreach ($url in $urls) {
    $i++
    $label = "URL $i/$($urls.Count)"
    if ($sudah -contains $url) { Tulis "$label sudah selesai, dilewati." "DarkGray"; continue }

    # Setiap URL ke subfolder sendiri: Downloader memberi nama file yang SAMA
    # (nama collection) untuk semua URL, jadi tanpa subfolder file saling menimpa.
    $sub = Join-Path $Folder ("bagian_{0:D2}" -f ($Mulai + $i - 1))
    New-Item -ItemType Directory -Force -Path $sub | Out-Null

    $berhasil = $false
    for ($coba = 1; $coba -le $Ulang; $coba++) {
        Tulis "$label percobaan $coba/$Ulang -> $sub" "Cyan"
        & $Java -jar "$Jar" "--directory=$sub" "--chunks=$Chunks" "$url" 2>&1 |
            ForEach-Object { "$_" } | Tee-Object -Variable keluaran | Out-Host
        $kode = $LASTEXITCODE
        $teks = ($keluaran | Out-String)
        $zip = Get-ChildItem -Path $sub -Filter *.zip -File -ErrorAction SilentlyContinue |
               Sort-Object Length -Descending | Select-Object -First 1
        $mb = if ($zip) { [math]::Round($zip.Length / 1MB, 1) } else { 0 }
        $adaPesanSelesai = $teks -match "(?i)downloaded"
        $adaPesanGagal = ($teks -replace "(?i)closed \[[0-9,]+\] \.\.\. retrying", "") -match $polaGagal
        if ($kode -eq 0 -and -not $adaPesanGagal -and $zip -and $zip.Length -gt 0 -and $adaPesanSelesai) {
            Tulis "$label berhasil: $($zip.Name), $mb MB." "Green"
            $berhasil = $true; break
        }
        $sebab = @()
        if ($kode -ne 0) { $sebab += "kode keluar $kode" }
        if ($adaPesanGagal) { $sebab += "pesan error dari Downloader" }
        if (-not $zip) { $sebab += "tidak ada file zip" }
        if (-not $adaPesanSelesai) { $sebab += "tidak ada pesan 'Downloaded'" }
        Tulis "$label gagal ($($sebab -join ', '))." "Yellow"
        if ($coba -lt $Ulang) { Start-Sleep -Seconds $Jeda }
    }

    if ($berhasil) {
        Add-Content -Path $catatanSelesai -Value $url
        Tulis "$label SELESAI." "Green"
    } else {
        $gagal += $i
        Tulis "$label GAGAL setelah $Ulang percobaan. Jalankan script lagi nanti untuk mengulang." "Red"
    }
}

if ($gagal.Count -eq 0) {
    Tulis "Semua URL selesai. Uji zip lalu ekstrak (lihat panduan)." "Green"
} else {
    Tulis ("URL yang gagal: nomor " + ($gagal -join ", ") + ". Jalankan script yang sama lagi; yang sudah selesai akan dilewati.") "Red"
}
