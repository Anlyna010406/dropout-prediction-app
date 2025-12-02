import streamlit as st
import pandas as pd
import numpy as np
from prediction import predict

st.title('Prediksi dropout mahasiswa')
col1, col2 = st.columns(2)
    
with col1:
        ipk = st.slider('IPK Kumulatif (0.0-4.0)', 0.0, 4.0, 2.8, 0.1, 
                        help="Indeks Prestasi Kumulatif mahasiswa")
        sks_lulus = st.number_input('Total SKS Lulus', 0, 160, 80, 5,
                                   help="Jumlah SKS yang telah berhasil diselesaikan")
        kehadiran = st.slider('Persentase Kehadiran (%)', 0, 100, 75, 5,
                             help="Persentase kehadiran dalam perkuliahan")
    
with col2:
        nilai_mtk = st.slider('Nilai Matematika Dasar (0-100)', 0, 100, 65, 5,
                             help="Nilai mata kuliah matematika dasar")
        nilai_bhs = st.slider('Nilai Bahasa Inggris (0-100)', 0, 100, 70, 5,
                             help="Nilai mata kuliah bahasa Inggris")
        semester = st.selectbox('Semester Saat Ini', 
                               ['1', '2', '3', '4', '5', '6', '7', '8', '>8'])