# PhotoAlign — menyelaraskan & crop foto eksperimen

Untuk serial foto yang diambil dari posisi kamera "sama", tapi kameranya sedikit
bergeser (misalnya waktu ganti baterai). Program ini:

1. Membaca satu folder / beberapa foto, urut berdasarkan waktu EXIF.
2. Mengelompokkan foto per **posisi kamera** (Posisi A, B, C…) secara otomatis.
3. Menghitung area yang terlihat di semua foto, dan menjadikannya **kotak penting**.
4. Menampilkan kotak itu di tiap posisi; kotaknya bisa diubah.
5. Meng-crop semua foto dengan ukuran sama, kotak penting tepat di tengah, sambil
   memotong sesedikit mungkin.

## Menjalankan

- **Ubuntu:** `dist/PhotoAlign`. Dari terminal: `./PhotoAlign`. Dari file manager:
  klik kanan → *Run as a Program* (double-click biasa di Nautilus tidak menjalankan
  program). Perlu beberapa detik sampai jendelanya muncul.
- **Windows:** `PhotoAlign.exe`. Lihat bagian *Build* di bawah.

## Cara pakai

1. **📂 Buka folder…** (atau **🖼 Pilih foto…**). Analisis langsung berjalan.
2. Panel kiri menampilkan foto per posisi kamera:
   - **Jeda**: waktu sejak foto sebelumnya. Tanda ⏱ = jeda panjang (mungkin ganti
     baterai). Foto setelah jeda panjang selalu diperiksa teliti.
   - **Perubahan**: seberapa jauh foto ini bergeser dari foto sebelumnya.
   - Baris posisi juga menunjukkan geser, **skala** (zoom) dan **rotasi** terhadap
     Posisi A (referensi).
   - Kalau ada yang salah kelompok: klik kanan foto → *Pindahkan ke*.
3. Di tengah ada dua garis. **Kotak kuning** = layar eksperimen, terdeteksi otomatis
   (area terang bertekstur speckle). **Garis hijau putus-putus** = hasil crop.
   Keduanya diatur program; kamu tidak perlu menggeser apa pun.
   - Centang **Overlay vs referensi** untuk mengecek: merah = foto referensi,
     biru-hijau = foto yang dipilih. Kalau layar eksperimen tampil abu-abu tanpa
     pinggiran berwarna, posisinya sudah selaras.
4. Panel kanan:
   - **Crop saja**: piksel asli, tidak ada yang diubah. Kalau zoom/rotasi kamera
     ikut berubah, program menampilkan seberapa jauh tepi crop meleset.
   - **Koreksi skala & rotasi**: posisi yang zoom/rotasinya berbeda diresampling
     (Lanczos) supaya seluruh area pas. Hasilnya TIFF.
   - Crop dibuat **sebesar mungkin** dengan layar eksperimen di tengah. Kalau foto
     tidak cukup lebar untuk benar-benar di tengah, crop tetap dibuat dan program
     menuliskan selisihnya.
   - **Format**. Setelah analisis, program menyimpan satu foto asli dalam tiap format
     (di latar belakang) lalu menampilkan perkiraan *ukuran file*, *waktu proses*,
     dan *ketepatan alignment* untuk seluruh foto:
     - *TIFF tanpa kompresi*: cepat, paling kompatibel, file besar.
     - *TIFF Deflate*: lossless dan ±25% lebih kecil, tapi menyimpannya lebih lambat.
     - *JPEG lossless*: data JPEG asli dipotong tanpa encode ulang, jadi ukurannya
       sama seperti aslinya. Posisi crop dibulatkan ke blok JPEG (16×8 px untuk
       kamera ini), sehingga alignment bisa meleset sampai ±8 px.
     - *JPEG kualitas tinggi*: hasil crop/koreksi disimpan sebagai JPEG baru
       (quality 98, subsampling warna sama dengan aslinya). **Tidak lossless**:
       rata-rata piksel berbeda ±0.6–1 tingkat (dari 255) dibanding aslinya, nyaris
       tak terlihat. File sedikit lebih kecil dari aslinya, alignment tepat 1 px,
       EXIF lengkap ikut tersimpan, dan bisa dipakai bersama *Koreksi skala & rotasi*.
5. **✂ Crop semua foto**. Di bawah tombol muncul progress bar (jumlah foto yang
   sudah tersimpan + perkiraan sisa waktu) dan tombol **Batal**. Hasil disimpan
   dengan nama sama di folder hasil (default: `aligned/` di dalam folder foto),
   ditambah `crop_log.csv` yang mencatat posisi crop dan transformasi tiap foto.
   Foto asli tidak pernah diubah.

## Cara kerja deteksi (supaya cepat untuk ratusan foto)

- Semua foto dibuka di resolusi 1/8 (cepat), lalu tiap foto dibandingkan dengan
  foto sebelumnya memakai phase correlation.
- Pasangan yang mencurigakan (jeda waktu panjang, ada geseran, atau korelasinya
  lemah) diperiksa ulang dengan feature matching (SIFT) di resolusi 1/4. Cara ini
  juga menangkap perubahan zoom dan rotasi.
- Hanya satu foto per kelompok yang diukur terhadap foto pertama. Kelompok dengan
  posisi sama digabung jadi satu posisi.
- Setelah itu, geseran tiap posisi diperhalus memakai isi layar eksperimen saja.
- Pengaturan *Toleransi geser* dan *Jeda dicek* ada di toolbar.
  Klik *Analisis ulang* setelah mengubahnya.

## Build

Executable harus di-build di OS tujuannya (tidak bisa cross-compile).

- **Ubuntu:** `./build_linux.sh` → `dist/PhotoAlign`
- **Windows:** install Python 3.10+ dari python.org (centang *Add python.exe to
  PATH*), lalu double-click `build_windows.bat` → `dist\PhotoAlign.exe`
- **Otomatis lewat GitHub:** push folder ini ke repo GitHub. Workflow
  `.github/workflows/build.yml` mem-build versi Windows & Linux, dan hasilnya bisa
  diunduh dari tab *Actions* → run terakhir → *Artifacts*.

Cek cepat tanpa UI: `PhotoAlign --selftest <folder foto> <folder output>`.

Menjalankan dari source: `pip install -r requirements.txt`, lalu `python main.py`.
