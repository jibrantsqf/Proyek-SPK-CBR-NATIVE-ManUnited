import streamlit as st
import pandas as pd
import time
import random
from Main import DataCleaner, NativeNormalizer, CBRNative

# Setup Halaman
st.set_page_config(page_title="CBR Man Utd Prediction", page_icon="")

st.title("Manchester United Transfer Predictor")
st.markdown("Sistem Pendukung Keputusan berbasis **Case-Based Reasoning (CBR)**.")

# LOAD DATA
@st.cache_data
def load_dataset():
    try:
        df = pd.read_csv('Data Transfer Man United - Data Transfer.csv')
        cleaner = DataCleaner(df)
        df_clean = cleaner.clean_data()
        
        normalizer = NativeNormalizer(df_clean)
        df_norm = normalizer.min_max_normalize()
        return df_clean, df_norm, normalizer
    except Exception as e:
        st.error(f"Gagal memuat data: {e}")
        return None, None, None

df_clean, df_norm, normalizer = load_dataset()

if df_clean is not None:
    cbr_engine = CBRNative(df_norm, df_clean)

    # Menu
    menu = st.sidebar.selectbox("Pilih Menu", ["Prediksi Pemain", "Evaluasi Model", "Dataset"])

    # Prediksi Pemain
    if menu == "Prediksi Pemain":
        st.header("Analisis Calon Pemain Baru")
        
        col1, col2 = st.columns(2)
        with col1:
            nama = st.text_input("Nama Pemain", "Contoh: Rasmus Hojlund")
            opsi_posisi = sorted(df_clean['Posisi'].astype(str).unique())
            posisi = st.selectbox("Posisi", opsi_posisi)
            opsi_liga = sorted(df_clean['Liga Asal'].astype(str).unique())
            liga = st.selectbox("Liga Asal", opsi_liga)
            usia = st.number_input("Usia", min_value=15, max_value=40, value=20)
            
        with col2:
            biaya = st.number_input("Biaya Transfer (Euro)", min_value=0.0, value=75000000.0)
            gol = st.number_input("Gol (Total)", min_value=0, value=0)
            assist = st.number_input("Assist (Total)", min_value=0, value=0)
            cs = st.number_input("Clean Sheet", min_value=0, value=0)
            menit = st.number_input("Menit Bermain", min_value=0, value=1000)

        # Analisis 
        if st.button("Analisis Sekarang"):
            # Siapkan Data Input Lengkap (Sesuai Kolom CSV)
            input_data = {
                'Nama': nama, 'Posisi': posisi, 'Liga Asal': liga,
                'Tim Asal': 'Unknown', 'Tim Tujuan': 'Man Utd', 
                'Liga Tujuan': 'Premier League', 'Musim': '2025-2026',
                'Usia': usia, 'Biaya Transfer': biaya,
                'Gol Sebelum Transfer': gol, 'Assist Sebelum Transfer': assist,
                'Clean Sheet Sebelum Transfer': cs, 'Menit Bermain': menit
            }
            
            # Proses Hitung
            norm_input = normalizer.transform_single(input_data)
            neighbors = cbr_engine.retrieve(norm_input, input_data, k=5)
            result_mesin, scores, _ = cbr_engine.reuse(neighbors)
            
            # Simpan ke Session State
            st.session_state['hasil_prediksi'] = result_mesin
            st.session_state['data_input'] = input_data
            st.session_state['neighbors'] = neighbors
            st.session_state['sudah_analisis'] = True

        # TAMPILKAN HASIL & MENU VALIDASI (REVISE & RETAIN)
        if st.session_state.get('sudah_analisis'):
            
            # Ambil dari memori
            hasil_mesin = st.session_state['hasil_prediksi']
            neighbors_result = st.session_state['neighbors']
            data_mentah = st.session_state['data_input']

            st.divider()
            st.subheader(f"Rekomendasi Sistem: {hasil_mesin.upper()}")
            
            if hasil_mesin == 'Sukses':
                st.success(f"Sistem memprediksi pemain ini: **SUKSES**")
            elif hasil_mesin == 'Biasa Saja':
                st.warning(f"Sistem memprediksi pemain ini: **BIASA SAJA**") 
            else:
                st.error(f"Sistem memprediksi pemain ini: **GAGAL**")

            # Detail Tetangga
            with st.expander("Lihat 5 Pemain Paling Mirip (Retrieve)"):
                for item in neighbors_result:
                    idx = item['index']
                    row = df_clean.iloc[idx]
                    sim = item['similarity'] * 100
                    st.info(f"**{row['Nama']}** - Mirip: {sim:.1f}% - Nasib: {row['Hasil Transfer']}")

            # revise dan Retain
            st.divider()
            st.write("Validasi & Penyimpanan")
            st.caption("Sebagai Manajer, Anda memiliki hak validasi akhir sebelum data disimpan.")
            
            with st.form("form_retain"):
                # REVISE: User Validasi
                idx_default = 0 if hasil_mesin == "Sukses" else 1
                keputusan_final = st.selectbox(
                    "Keputusan Final (Validasi Anda):", 
                    options=["Sukses", "Gagal", "Biasa Saja"],
                    index=idx_default,
                    help="Jika prediksi mesin salah, Anda bisa merevisinya di sini."
                )
                
                # RETAIN: Simpan
                submit_simpan = st.form_submit_button("Simpan ke Database")

                if submit_simpan:
                    # Gabungkan data input dengan keputusan final
                    data_lengkap = data_mentah.copy()
                    data_lengkap['Hasil Transfer'] = keputusan_final
                    
                    # Panggil Fungsi Retain dari Main.py
                    sukses, pesan = cbr_engine.retain(data_lengkap)
                    
                    if sukses:
                        st.success(f"Data {data_mentah['Nama']} berhasil disimpan dengan status '{keputusan_final}'.")
                        st.balloons()
                        time.sleep(2)
                        st.session_state['sudah_analisis'] = False 
                        st.cache_data.clear() 
                        st.rerun() 
                    else:
                        st.error(pesan) 

    # EVALUASI MODEL
    elif menu == "Evaluasi Model":
        st.header("Evaluasi K-Fold Cross Validation")
        if st.button("Jalankan Evaluasi (5-Fold)"):
            progress_bar = st.progress(0)
            status_text = st.empty()    
            random.seed(11) # Seed tetap biar konsisten

            k = 5
            total_data = len(df_clean)
            indices = list(range(total_data))
            random.shuffle(indices)
            
            benar = 0
            labels = ['Sukses', 'Gagal', 'Biasa Saja']
            matrix = {asli: {pred: 0 for pred in labels} for asli in labels}
            
            for fold in range(k):
                status_text.text(f"Memproses Fold {fold+1}/{k}...")
                test_idx = indices[fold * (total_data // k) : (fold + 1) * (total_data // k)]
                train_idx = [i for i in indices if i not in test_idx]
                
                train_raw = df_clean.iloc[train_idx]
                train_norm = df_norm.iloc[train_idx]
                test_raw = df_clean.iloc[test_idx]
                test_norm = df_norm.iloc[test_idx]
                
                eval_cbr = CBRNative(train_norm, train_raw)
                
                for i in range(len(test_raw)):
                    t_row = test_raw.iloc[i]
                    t_norm = test_norm.iloc[i]
                    
                    neigh = eval_cbr.retrieve(t_norm, t_row, k=5)
                    pred, _, _ = eval_cbr.reuse(neigh)
                    actual = t_row['Hasil Transfer']
                    
                    if pred in labels and actual in labels:
                        matrix[actual][pred] += 1
                        if pred == actual: benar += 1
                
                progress_bar.progress((fold + 1) / k)
                
            akurasi = benar / total_data if total_data > 0 else 0
            status_text.text("Evaluasi Selesai!")
            st.metric(label="Akurasi Global", value=f"{akurasi:.2%}")
            st.write("### Confusion Matrix")
            st.dataframe(pd.DataFrame(matrix).T)

    # Dataset
    elif menu == "Dataset":
        st.header("Data Pemain")
        st.dataframe(df_clean)
        st.write(f"Total Data: {len(df_clean)} baris")