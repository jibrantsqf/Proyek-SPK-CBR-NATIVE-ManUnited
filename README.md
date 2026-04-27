# Manchester United Transfer Predictor (CBR System)

## 📌 Deskripsi Proyek
Proyek ini adalah sistem pendukung keputusan berbasis **Case-Based Reasoning (CBR)** yang dirancang untuk memprediksi potensi keberhasilan transfer pemain sepak bola ke Manchester United. Sistem ini menganalisis kemiripan (*similarity*) calon pemain baru dengan data historis transfer pemain sebelumnya untuk memberikan rekomendasi apakah transfer tersebut akan menjadi "Sukses", "Gagal", atau "Biasa Saja".

## 🛠️ Fitur Utama
* **Analisis Prediksi**: Menghitung skor kemiripan menggunakan metrik jarak (Distance-based similarity) dengan pembobotan fitur yang dinamis berdasarkan posisi pemain.
* **Retrieve, Reuse, Revise, Retain**: Mengimplementasikan empat siklus dasar CBR:
    * **Retrieve**: Mencari 5 pemain paling mirip dari dataset.
    * **Reuse**: Memberikan rekomendasi berdasarkan *weighted voting* dari tetangga terdekat.
    * **Revise**: Memberikan hak validasi bagi manajer untuk mengoreksi hasil prediksi mesin.
    * **Retain**: Menyimpan kasus baru ke dalam dataset untuk memperkaya basis pengetahuan (*knowledge base*).
* **Evaluasi Model**: Dilengkapi dengan fitur **5-Fold Cross-Validation** untuk mengukur akurasi model dan menampilkan *Confusion Matrix*.
* **Dashboard Interaktif**: Dibangun menggunakan **Streamlit** untuk antarmuka pengguna yang intuitif.

## 🚀 Cara Menjalankan Secara Lokal
1. **Clone repository ini** atau unduh file proyek.
2. **Install library** yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
