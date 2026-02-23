import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Fisika Komputasi", layout="wide")
st.title("📊 Dashboard Analisis Data Siswa")
st.markdown("Tugas Mata Kuliah Fisika Komputasi")

# ==========================================================
# LOAD DATA
# ==========================================================
@st.cache_data
def load_data():
    # GANTI dengan nama file Excel Anda
    df = pd.read_excel("data_simulasi_50_siswa_20_soal.xlsx")
    
    # Ambil data dari R1 sampai R50 saja
    df = df.iloc[0:50]
    
    return df

try:
    df = load_data()
    st.success("✅ Data berhasil dimuat!")
    
    with st.expander("📋 Lihat Data Mentah"):
        st.dataframe(df)
    
    # ==========================================================
    # PERSIAPAN DATA
    # ==========================================================
    data_indikator = df.iloc[:, 1:6].copy()
    data_indikator.columns = [
        'Soal 1 (Kemudahan)',
        'Soal 2 (Kejelasan)', 
        'Soal 3 (Kecepatan)',
        'Soal 4 (Responsif)',
        'Soal 5 (Kepuasan)'
    ]
    
    data_indikator = data_indikator.apply(pd.to_numeric, errors='coerce')
    
    # ==========================================================
    # METRIK UTAMA
    # ==========================================================
    st.header("📌 Ringkasan Data")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Jumlah Responden", len(data_indikator))
    
    with col2:
        st.metric("Rata-rata Skor", f"{data_indikator.mean().mean():.2f}")
    
    with col3:
        st.metric("Skor Tertinggi", data_indikator.max().max())
    
    with col4:
        st.metric("Skor Terendah", data_indikator.min().min())
    
    st.divider()
    
    # ==========================================================
    # 1️⃣ STATISTIK DESKRIPTIF
    # ==========================================================
    st.header("1️⃣ Statistik Deskriptif per Soal")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Rata-rata Skor")
        fig_mean, ax_mean = plt.subplots(figsize=(8, 5))
        
        mean_scores = data_indikator.mean()
        bars = ax_mean.bar(mean_scores.index, mean_scores.values, 
                          color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'])
        
        ax_mean.set_ylabel('Rata-rata Skor (1-4)')
        ax_mean.set_ylim(0, 4)
        ax_mean.tick_params(axis='x', rotation=45)
        
        for bar in bars:
            height = bar.get_height()
            ax_mean.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        f'{height:.2f}', ha='center', va='bottom')
        
        st.pyplot(fig_mean)
    
    with col2:
        st.subheader("Statistik Lengkap")
        st.dataframe(data_indikator.describe())
    
    st.divider()
    
    # ==========================================================
    # 2️⃣ DISTRIBUSI SKOR
    # ==========================================================
    st.header("2️⃣ Distribusi Skor Jawaban")
    
    soal_pilihan = st.selectbox("Pilih Soal:", data_indikator.columns)
    
    fig_dist, ax_dist = plt.subplots(figsize=(8, 5))
    
    frekuensi = data_indikator[soal_pilihan].value_counts().sort_index()
    bars = ax_dist.bar(frekuensi.index, frekuensi.values, 
                       color='#3498db', edgecolor='black')
    
    ax_dist.set_xlabel('Skor')
    ax_dist.set_ylabel('Jumlah Responden')
    ax_dist.set_title(f'Distribusi Skor - {soal_pilihan}')
    ax_dist.set_xticks([1, 2, 3, 4])
    
    for bar in bars:
        height = bar.get_height()
        ax_dist.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{int(height)}', ha='center', va='bottom')
    
    st.pyplot(fig_dist)
    
    st.divider()
    
    # ==========================================================
    # 3️⃣ ANALISIS GAP
    # ==========================================================
    st.header("3️⃣ Analisis GAP")
    
    skor_maks = 4
    gap = skor_maks - mean_scores
    
    fig_gap, ax_gap = plt.subplots(figsize=(10, 5))
    
    colors = ['red' if g == gap.max() else 'orange' for g in gap.values]
    bars = ax_gap.bar(gap.index, gap.values, color=colors)
    
    ax_gap.set_ylabel('Nilai Gap')
    ax_gap.set_title('Gap per Indikator')
    ax_gap.tick_params(axis='x', rotation=45)
    
    for bar in bars:
        height = bar.get_height()
        ax_gap.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                   f'{height:.2f}', ha='center', va='bottom')
    
    st.pyplot(fig_gap)
    
    prioritas = gap.idxmax()
    st.warning(f"📌 **Prioritas perbaikan**: {prioritas}")
    
    st.divider()
    
    # ==========================================================
    # 4️⃣ SEGMENTASI
    # ==========================================================
    st.header("4️⃣ Segmentasi Siswa")
    
    n_clusters = st.slider("Jumlah Cluster:", 2, 4, 3)
    
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data_indikator.fillna(data_indikator.mean()))
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(data_scaled)
    
    data_with_cluster = data_indikator.copy()
    data_with_cluster['Cluster'] = clusters
    
    cluster_profile = data_with_cluster.groupby('Cluster').mean()
    cluster_profile = cluster_profile.sort_values(by=data_indikator.columns[-1], ascending=False)
    
    nama_cluster = ['Sangat Puas', 'Puas', 'Cukup', 'Kurang', 'Tidak Puas']
    cluster_profile['Segment'] = nama_cluster[:len(cluster_profile)]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Profil per Cluster")
        st.dataframe(cluster_profile)
    
    with col2:
        st.subheader("📈 Jumlah per Cluster")
        jumlah = data_with_cluster['Cluster'].value_counts().sort_index()
        
        fig_pie, ax_pie = plt.subplots()
        ax_pie.pie(jumlah.values, 
                  labels=cluster_profile['Segment'].values,
                  autopct='%1.1f%%',
                  colors=['#2ecc71', '#f1c40f', '#e74c3c', '#3498db', '#9b59b6'][:n_clusters])
        ax_pie.set_title('Distribusi Cluster')
        st.pyplot(fig_pie)
    
    st.divider()
    
    # ==========================================================
    # 5️⃣ REKOMENDASI
    # ==========================================================
    st.header("5️⃣ Rekomendasi")
    
    skor_terendah = mean_scores.idxmin()
    skor_tertinggi = mean_scores.idxmax()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"✨ **Kelebihan**: {skor_tertinggi} ({mean_scores.max():.2f})")
    
    with col2:
        st.error(f"⚠️ **Perlu Perbaikan**: {skor_terendah} ({mean_scores.min():.2f})")
    
    if len(cluster_profile) >= 2:
        cluster_terbaik = cluster_profile.iloc[0]
        cluster_terburuk = cluster_profile.iloc[-1]
        
        st.markdown("---")
        st.subheader("📋 Saran:")
        
        st.markdown(f"""
        **Segmen {cluster_terburuk['Segment']}**: Fokus perbaiki **{cluster_terburuk.drop('Segment').idxmin()}**
        
        **Segmen {cluster_terbaik['Segment']}**: Pertahankan **{cluster_terbaik.drop('Segment').idxmax()}**
        """)
    
    st.success("✅ Analisis selesai!")

except Exception as e:
    st.error(f"❌ Error: {e}")
    st.info("Pastikan file Excel sudah diupload!")
