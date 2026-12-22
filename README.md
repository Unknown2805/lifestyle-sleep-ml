# Lelap — Prediksi Kualitas Tidur & Kesiapan Fokus Harian

Aplikasi web berbasis **Flask + scikit-learn / CatBoost** (backend) dan **HTML + Tailwind CSS + D3.js** (frontend) untuk memprediksi kualitas tidur (skala 1–10) dari profil gaya hidup, lengkap dengan simulasi *What-If* dan indeks kesiapan fokus.

## Struktur Folder

```text
lelap/
├── backend/
│   ├── app.py              # REST API Flask + penyaji frontend
│   ├── train_model.py      # Pipeline training & evaluasi (Ridge, Random Forest, CatBoost)
│   └── models/             # Model (.joblib) & metadata hasil training
├── frontend/index.html     # Antarmuka web (Flask)
├── streamlit_app.py        # Antarmuka Streamlit (memakai backend yang sama)
├── .streamlit/config.toml  # Tema Streamlit
├── analysis/
│   ├── eda.py              # EDA: distribusi, korelasi, temuan duplikat
│   ├── make_figures.py     # Grafik hasil model, diagram (Gambar 5-11) + tabel hasil
│   ├── figures/            # Hasil grafik (.png)
│   ├── eda_summary.json    # Angka ringkasan EDA
│   └── tabel_hasil.md      # Tabel perbandingan model
├── dataset/                # Sleep Health and Lifestyle Dataset (Kaggle)
├── requirements.txt        # Dependensi aplikasi (deploy)
├── requirements-dev.txt    # Tambahan untuk skrip analysis (matplotlib)
├── Procfile                # Untuk Railway / Heroku-style
└── render.yaml             # Untuk Render
```

## Menjalankan Lokal

```bash
pip install -r requirements.txt
python backend/train_model.py     # opsional; model dilatih otomatis jika belum ada
python backend/app.py             # buka http://127.0.0.1:5000
```

## Menjalankan Versi Streamlit

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py     # buka http://localhost:8501
```

`streamlit_app.py` hanya membungkus `backend/app.py` (fungsi `predict_profile` yang sama dengan API Flask), sehingga hasil prediksinya identik dengan versi web Flask.

## Menjalankan Analisis (untuk laporan)

```bash
pip install -r requirements-dev.txt
python backend/train_model.py       # latih + tuning, hasil evaluasi disimpan di backend/models/
python analysis/eda.py              # grafik EDA
python analysis/make_figures.py     # grafik hasil model + tabel_hasil.md
```

## Deploy ke Streamlit Community Cloud

1. Push proyek ke repository GitHub (publik, atau beri akses pada Streamlit).
2. Buka [share.streamlit.io](https://share.streamlit.io), klik **Create app**, lalu pilih repository dan branch.
3. Isi **Main file path** dengan `streamlit_app.py`.
4. Di **Advanced settings**, pilih **Python 3.12**.
5. Klik **Deploy**. Jika file model tidak cocok dengan versi library di server, model dilatih ulang otomatis (sekitar 1 menit) saat pertama kali dibuka.

## Deploy (Render)

1. Upload folder ini ke repository GitHub.
2. Di Render: **New → Blueprint** (atau **Web Service**) → pilih repo. `render.yaml` sudah mengatur build dan start command.
3. Tunggu build selesai (model dilatih saat build), lalu buka URL yang diberikan.

Untuk platform lain, gunakan start command di `Procfile`.
Endpoint `/api/retrain` nonaktif secara default; aktifkan dengan menambah environment variable `RETRAIN_TOKEN` dan kirim header `X-Retrain-Token`.

## Catatan Metodologi

- **Machine learning**: *supervised regression*. Target `Quality of Sleep` (1–10).
- **Evaluasi**: data uji (20%) dipisahkan sekali di awal dan tidak dipakai saat tuning. Tiga model (Ridge, Random Forest, CatBoost) dibandingkan dalam kondisi *baseline* dan setelah tuning (`GridSearchCV` untuk Ridge, `RandomizedSearchCV` 40 kombinasi untuk Random Forest dan CatBoost), semuanya dengan 5-fold CV pada data latih. Model terbaik dipilih dari CV MAE.
- **Estimasi tambahan**: karena data uji hanya 22 baris, hasil satu kali split sangat berfluktuasi. Karena itu dilaporkan juga R² validasi berulang 5×5-fold pada seluruh data.
- **Indeks Kesiapan Fokus** (0–100) adalah skor heuristik berbasis aturan (bukan hasil ML) dari kualitas tidur, durasi tidur, stres, dan aktivitas fisik.
- **Kualitas data**: dataset mentah berisi 374 baris, tetapi hanya **109 yang unik bagi model**. Duplikat dibuang sebelum pembagian data agar baris yang sama tidak muncul di data latih dan uji. Dataset ini juga sintetis, jadi performa yang baik belum tentu berlaku di dunia nyata.
- Aplikasi ini bukan alat diagnosis klinis.
