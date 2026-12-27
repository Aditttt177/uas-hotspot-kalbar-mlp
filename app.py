import os
import datetime as dt
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Dashboard Prediksi Hotspot Kalbar",
    page_icon="🔥",
    layout="wide"
)

@st.cache_resource
def load_models():
    model = joblib.load("mlp_hotspot_kalbar.joblib")
    scaler = joblib.load("scaler_hotspot_kalbar.joblib")
    return model, scaler

@st.cache_data
def load_data():
    df_prep = pd.read_csv("kalbar_preprocessed.csv")
    df_prep["date"] = pd.to_datetime(df_prep["date"])
    df_pred = pd.read_csv("hasil_prediksi_kalbar.csv")
    df_pred["date"] = pd.to_datetime(df_pred["date"])
    return df_prep, df_pred

@st.cache_data
def load_spatial_data(filename="viirs-jpss1_2025_Indonesia.csv"):
    df_sp = pd.read_csv(filename)
    # Filter bounding box wilayah Provinsi Kalimantan Barat
    df_sp = df_sp[
        (df_sp["latitude"].between(-3.1, 2.1)) &
        (df_sp["longitude"].between(108.5, 114.2))
    ].copy()
    if "acq_date" in df_sp.columns:
        df_sp["acq_date"] = pd.to_datetime(df_sp["acq_date"], errors="coerce")
        df_sp["month"] = df_sp["acq_date"].dt.month
    if "confidence" in df_sp.columns:
        conf_map = {
            "h": "High (Tinggi)", "high": "High (Tinggi)",
            "n": "Nominal (Sedang)", "nominal": "Nominal (Sedang)",
            "l": "Low (Rendah)", "low": "Low (Rendah)"
        }
        df_sp["conf_label"] = (
            df_sp["confidence"].astype(str).str.lower().str.strip().map(conf_map).fillna("Lainnya")
        )
    return df_sp

def status_karhutla(nilai):
    if nilai < 25:
        return "🟢 AMAN / RENDAH"
    elif nilai < 100:
        return "🟡 WASPADA"
    elif nilai < 300:
        return "🟠 SIAGA KARHUTLA"
    else:
        return "🔴 AWAS / DARURAT KARHUTLA"

st.title("🔥 Dashboard Prediksi Titik Panas (Hotspot) Karhutla Kalimantan Barat")
st.markdown(
    "**Model:** Multi-Layer Perceptron (MLP) Arsitektur `(64, 32)` | "
    "**Sumber Data:** Satelit VIIRS SNPP (2012–2026) & NASA FIRMS (2025)"
)
st.divider()

try:
    mlp_model, scaler = load_models()
    df_prep, df_pred = load_data()
except Exception as e:
    st.error(
        "Pastikan file `mlp_hotspot_kalbar.joblib`, `scaler_hotspot_kalbar.joblib`, "
        "`kalbar_preprocessed.csv`, dan `hasil_prediksi_kalbar.csv` berada satu folder "
        f"dengan `app.py`.\n\nDetail error: {e}"
    )
    st.stop()

excluded_cols = [
    "date", "province", "hotspots_snpp",
    "hotspots_noaa20", "high_confidence_snpp", "frp_sum_snpp"
]
feature_cols = [c for c in df_prep.columns if c not in excluded_cols]

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Evaluasi & Prediksi MLP",
    "📊 Tren Historis (2012–2026)",
    "🧪 Simulasi Prediksi",
    "🗺️ Peta Spasial NASA 2025"
])

# ==================== TAB 1: EVALUASI & PREDIKSI ====================
with tab1:
    st.subheader("Performa Model Multi-Layer Perceptron pada Data Uji (2024–2026)")

    tahun_uji = sorted(df_pred["date"].dt.year.unique().tolist())
    opsi_periode = ["Semua (2024–2026)"] + [str(t) for t in tahun_uji]
    pilihan = st.selectbox("Pilih Periode Data Uji:", opsi_periode)

    if pilihan == "Semua (2024–2026)":
        df_show = df_pred.copy()
    else:
        df_show = df_pred[df_pred["date"].dt.year == int(pilihan)].copy()

    mae_val = mean_absolute_error(df_show["hotspots_snpp"], df_show["prediksi_mlp"])
    rmse_val = np.sqrt(mean_squared_error(df_show["hotspots_snpp"], df_show["prediksi_mlp"]))
    r2_val = r2_score(df_show["hotspots_snpp"], df_show["prediksi_mlp"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Arsitektur Terbaik", "(64, 32)")
    m2.metric("MAE (Rata-rata Error)", f"{mae_val:.2f} hotspot")
    m3.metric("RMSE", f"{rmse_val:.2f} hotspot")
    m4.metric("R² Score", f"{r2_val:.4f}")

    fig_eval = go.Figure()
    fig_eval.add_trace(go.Scatter(
        x=df_show["date"], y=df_show["hotspots_snpp"],
        mode="lines", name="Aktual (Satelit VIIRS SNPP)",
        line=dict(color="#1f77b4", width=1.6)
    ))
    fig_eval.add_trace(go.Scatter(
        x=df_show["date"], y=df_show["prediksi_mlp"],
        mode="lines", name="Prediksi MLP (64, 32)",
        line=dict(color="#d62728", width=1.5, dash="dash")
    ))
    fig_eval.update_layout(
        title=f"Perbandingan Jumlah Titik Panas Harian: Aktual vs Prediksi MLP ({pilihan})",
        xaxis_title="Tanggal", yaxis_title="Jumlah Titik Panas (Hotspot)",
        hovermode="x unified", height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_eval, use_container_width=True)

    col_t1, col_t2 = st.columns([1.2, 1])
    with col_t1:
        st.markdown("**Perbandingan Eksperimen 4 Arsitektur MLP (Data Uji 2024–2026)**")
        df_eks = pd.DataFrame([
            {"Arsitektur Hidden Layer": "(32,)", "Epoch Berhenti": 123, "MAE": 73.34, "RMSE": 208.22, "R² Score": 0.6625},
            {"Arsitektur Hidden Layer": "(64, 32) [Terbaik]", "Epoch Berhenti": 168, "MAE": 68.48, "RMSE": 199.05, "R² Score": 0.6915},
            {"Arsitektur Hidden Layer": "(100, 50)", "Epoch Berhenti": 51, "MAE": 70.64, "RMSE": 202.05, "R² Score": 0.6822},
            {"Arsitektur Hidden Layer": "(128, 64, 32)", "Epoch Berhenti": 32, "MAE": 70.39, "RMSE": 201.66, "R² Score": 0.6834},
        ])
        st.dataframe(df_eks, use_container_width=True, hide_index=True)

    with col_t2:
        st.markdown("**Kurva Konvergensi Training Loss (MSE)**")
        loss_df = pd.DataFrame({
            "Epoch": range(1, len(mlp_model.loss_curve_) + 1),
            "Loss": mlp_model.loss_curve_
        })
        fig_loss = px.line(loss_df, x="Epoch", y="Loss")
        fig_loss.update_traces(line_color="#2ca02c", line_width=2)
        fig_loss.update_layout(height=270, margin=dict(t=20, b=20))
        st.plotly_chart(fig_loss, use_container_width=True)

# ==================== TAB 2: TREN HISTORIS ====================
with tab2:
    st.subheader("Analisis Pola Historis & Musiman Karhutla Kalimantan Barat")

    df_hist = df_prep.copy()
    df_hist["year"] = df_hist["date"].dt.year
    nama_bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

    col_l, col_r = st.columns(2)
    with col_l:
        yearly = df_hist.groupby("year")["hotspots_snpp"].sum().reset_index()
        fig_y = px.bar(
            yearly, x="year", y="hotspots_snpp",
            title="Total Kemunculan Titik Panas per Tahun (2012–2026)",
            labels={"year": "Tahun", "hotspots_snpp": "Total Hotspot (VIIRS SNPP)"}
        )
        fig_y.update_traces(marker_color="#d95f02")
        fig_y.update_layout(height=400)
        st.plotly_chart(fig_y, use_container_width=True)

    with col_r:
        monthly = df_hist.groupby("month")["hotspots_snpp"].mean().reset_index()
        monthly["Bulan"] = monthly["month"].apply(lambda m: nama_bulan[int(m) - 1])
        fig_m = px.line(
            monthly, x="Bulan", y="hotspots_snpp", markers=True,
            title="Rata-Rata Titik Panas Harian per Bulan (Siklus Musiman)",
            labels={"Bulan": "Bulan", "hotspots_snpp": "Rata-Rata Hotspot / Hari"}
        )
        fig_m.update_traces(line_color="#1b9e77", line_width=2.5, marker=dict(size=7))
        fig_m.update_layout(height=400)
        st.plotly_chart(fig_m, use_container_width=True)

    with st.expander("Lihat Tabel Data Historis Terbaru (Preprocessed)"):
        st.dataframe(
            df_hist[["date", "hotspots_snpp", "hotspots_noaa20", "high_confidence_snpp", "frp_sum_snpp"]].tail(20),
            use_container_width=True
        )

# ==================== TAB 3: SIMULASI PREDIKSI ====================
with tab3:
    st.subheader("Simulasi Prediksi Jumlah Titik Panas Harian")

    presets = {
        "Manual / Custom": dict(tgl=dt.date(2026, 8, 15), h1=25, h2=20, h3=18, h7=12, h14=8, r30=15.0, frp=9.0),
        "Musim Hujan (Titik Panas Rendah)": dict(tgl=dt.date(2026, 1, 15), h1=2, h2=1, h3=0, h7=3, h14=2, r30=2.5, frp=6.5),
        "Awal Kemarau (Waspada)": dict(tgl=dt.date(2026, 7, 10), h1=85, h2=70, h3=60, h7=45, h14=25, r30=40.0, frp=9.5),
        "Puncak Kemarau (Siaga Tinggi)": dict(tgl=dt.date(2026, 8, 25), h1=650, h2=580, h3=490, h7=320, h14=150, r30=280.0, frp=12.2),
    }

    pilihan_preset = st.radio(
        "Pilih Preset Skenario Cepat (atau atur angka secara manual di bawah):",
        list(presets.keys()),
        index=3,
        horizontal=True
    )
    p = presets[pilihan_preset]

    c1, c2, c3 = st.columns(3)
    with c1:
        tgl_target = st.date_input("Tanggal Target Prediksi", value=p["tgl"], key=f"tgl_{pilihan_preset}")
        lag_1 = st.number_input("Hotspot Kemarin (H-1)", min_value=0, value=p["h1"], step=10, key=f"h1_{pilihan_preset}")
        lag_2 = st.number_input("Hotspot 2 Hari Lalu (H-2)", min_value=0, value=p["h2"], step=10, key=f"h2_{pilihan_preset}")

    with c2:
        lag_3 = st.number_input("Hotspot 3 Hari Lalu (H-3)", min_value=0, value=p["h3"], step=10, key=f"h3_{pilihan_preset}")
        lag_7 = st.number_input("Hotspot 7 Hari Lalu (H-7)", min_value=0, value=p["h7"], step=10, key=f"h7_{pilihan_preset}")
        lag_14 = st.number_input("Hotspot 14 Hari Lalu (H-14)", min_value=0, value=p["h14"], step=10, key=f"h14_{pilihan_preset}")

    with c3:
        roll_mean_30 = st.number_input(
            "Rata-rata Hotspot 30 Hari Terakhir", min_value=0.0, value=p["r30"], step=5.0,
            format="%.2f", key=f"r30_{pilihan_preset}"
        )
        frp_avg = st.number_input(
            "Estimasi Rata-rata FRP per Hotspot (MW)", min_value=0.0, value=p["frp"], step=0.5,
            format="%.2f", key=f"frp_{pilihan_preset}"
        )

    if st.button("Hitung Prediksi MLP", type="primary"):
        doy = tgl_target.timetuple().tm_yday
        roll_mean_7 = float(np.mean([lag_1, lag_2, lag_3, lag_7]))
        roll_max_7 = float(np.max([lag_1, lag_2, lag_3, lag_7]))

        row_dict = {
            "lag_1": lag_1, "frp_lag_1": lag_1 * frp_avg,
            "lag_2": lag_2, "frp_lag_2": lag_2 * frp_avg,
            "lag_3": lag_3, "frp_lag_3": lag_3 * frp_avg,
            "lag_7": lag_7, "frp_lag_7": lag_7 * frp_avg,
            "lag_14": lag_14, "frp_lag_14": lag_14 * frp_avg,
            "roll_mean_7": roll_mean_7,
            "roll_max_7": roll_max_7,
            "roll_mean_30": roll_mean_30,
            "frp_roll_mean_7": roll_mean_7 * frp_avg,
            "high_conf_lag_1": lag_1 * 0.04,
            "month": tgl_target.month,
            "dayofyear": doy,
            "sin_doy": np.sin(2 * np.pi * doy / 365.25),
            "cos_doy": np.cos(2 * np.pi * doy / 365.25),
        }

        X_in = pd.DataFrame([row_dict])[feature_cols]
        pred_val = float(np.clip(mlp_model.predict(scaler.transform(X_in))[0], 0, None))
        status_txt = status_karhutla(pred_val)
        tgl_str = tgl_target.strftime("%d %B %Y")

        st.success(
            f"**Hasil Prediksi Tanggal {tgl_str}: {round(pred_val):,} Titik Panas "
            f"({pred_val:.2f}) — Status: {status_txt}**"
        )

# ==================== TAB 4: PETA SPASIAL NASA 2025 ====================
with tab4:
    st.subheader("Peta Sebaran Spasial Titik Panas Kalimantan Barat (Tahun 2025)")

    csv_spasial = "viirs-jpss1_2025_Indonesia.csv"
    if os.path.exists(csv_spasial):
        df_sp = load_spatial_data(csv_spasial)

        cf1, cf2 = st.columns(2)
        nama_bulan_full = [
            "Januari", "Februari", "Maret", "April", "Mei", "Juni",
            "Juli", "Agustus", "September", "Oktober", "November", "Desember"
        ]
        with cf1:
            bulan_opsi = ["Semua Bulan (2025)"] + nama_bulan_full
            pilihan_bulan = st.selectbox("Filter Bulan (Tahun 2025):", bulan_opsi)
        with cf2:
            opsi_conf = sorted(df_sp["conf_label"].unique().tolist()) if "conf_label" in df_sp.columns else []
            default_conf = [c for c in ["High (Tinggi)", "Nominal (Sedang)"] if c in opsi_conf]
            if not default_conf:
                default_conf = opsi_conf
            pilihan_conf = st.multiselect("Tingkat Kepercayaan Sensor (Confidence):", opsi_conf, default=default_conf)

        df_map = df_sp.copy()
        if pilihan_bulan != "Semua Bulan (2025)" and "month" in df_map.columns:
            idx_bulan = nama_bulan_full.index(pilihan_bulan) + 1
            df_map = df_map[df_map["month"] == idx_bulan]
        if pilihan_conf and "conf_label" in df_map.columns:
            df_map = df_map[df_map["conf_label"].isin(pilihan_conf)]

        st.write(f"Menampilkan **{len(df_map):,} titik panas** terdeteksi satelit VIIRS.")
        st.markdown("**Sebaran Koordinat & Intensitas Radiasi Panas (FRP) di Kalbar 2025**")

        if len(df_map) > 0:
            hover_cols = [c for c in ["acq_date", "frp", "conf_label"] if c in df_map.columns]
            if hasattr(px, "scatter_map"):
                fig_map = px.scatter_map(
                    df_map, lat="latitude", lon="longitude",
                    color="frp" if "frp" in df_map.columns else None,
                    hover_data=hover_cols,
                    color_continuous_scale="YlOrRd",
                    zoom=5.8, center={"lat": -0.2, "lon": 111.0},
                    map_style="open-street-map", height=520
                )
            else:
                fig_map = px.scatter_mapbox(
                    df_map, lat="latitude", lon="longitude",
                    color="frp" if "frp" in df_map.columns else None,
                    hover_data=hover_cols,
                    color_continuous_scale="YlOrRd",
                    zoom=5.8, center={"lat": -0.2, "lon": 111.0},
                    mapbox_style="open-street-map", height=520
                )
            fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.warning("Tidak ada titik panas pada kombinasi filter yang dipilih.")
    else:
        st.info(
            "File `viirs-jpss1_2025_Indonesia.csv` tidak ditemukan. "
            "Menampilkan peta indeks kerawanan 14 kabupaten/kota Kalimantan Barat."
        )
        kab_kalbar = pd.DataFrame({
            "Kabupaten/Kota": [
                "Ketapang", "Sintang", "Kapuas Hulu", "Sanggau", "Kubu Raya",
                "Landak", "Sambas", "Bengkayang", "Melawi", "Sekadau",
                "Kayong Utara", "Mempawah", "Kota Pontianak", "Kota Singkawang"
            ],
            "lat": [-1.83, 0.07, 0.82, 0.12, -0.45, 0.42, 1.36, 0.82, -0.34, 0.01, -1.23, 0.36, -0.02, 0.91],
            "lon": [110.48, 111.50, 112.93, 110.59, 109.42, 109.76, 109.30, 109.48, 111.70, 110.95, 110.10, 109.18, 109.34, 108.98],
            "Indeks_Kerawanan": [92, 85, 78, 76, 84, 68, 71, 65, 74, 67, 79, 63, 45, 52]
        })
        if hasattr(px, "scatter_map"):
            fig_map = px.scatter_map(
                kab_kalbar, lat="lat", lon="lon", size="Indeks_Kerawanan", color="Indeks_Kerawanan",
                hover_name="Kabupaten/Kota", color_continuous_scale="OrRd", size_max=25,
                zoom=5.8, center={"lat": -0.2, "lon": 111.0}, map_style="open-street-map", height=500
            )
        else:
            fig_map = px.scatter_mapbox(
                kab_kalbar, lat="lat", lon="lon", size="Indeks_Kerawanan", color="Indeks_Kerawanan",
                hover_name="Kabupaten/Kota", color_continuous_scale="OrRd", size_max=25,
                zoom=5.8, center={"lat": -0.2, "lon": 111.0}, mapbox_style="open-street-map", height=500
            )
        st.plotly_chart(fig_map, use_container_width=True)