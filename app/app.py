
# ============================================================
# LETTUCE INTELLIGENCE
# Sistem Pakar FCM–Gaussian–Mamdani
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ============================================================
# 1. KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Lettuce Intelligence",
    page_icon="🌱",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #f4f8f4;
    color: #173d2c;
}
[data-testid="stSidebar"] {
    background-color: #e0eee3;
}
[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 1px solid #c8ddce;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 2. PARAMETER MODEL
# ============================================================

LABELS = ["Rendah", "Sedang", "Tinggi"]

MU = np.array([
    [6.120137, 6.399690, 6.677174],
    [460.922669, 594.417633, 738.051250]
])

SIGMA = np.array([
    [0.117699, 0.119182, 0.115002],
    [54.011088, 57.820230, 56.330822]
])

RULE = np.array([
    [2, 2, 1],
    [2, 2, 1],
    [2, 2, 1]
], dtype=int)

PH_RANGE = (5.6, 7.0)
TDS_RANGE = (740.0, 1200.0)

THRESHOLD = 51.26405374656596

Z = np.linspace(0, 100, 1001)

OUTPUTS = np.array([
    np.clip((40 - Z) / 20, 0, 1),
    np.maximum(0, 1 - np.abs(Z - 50) / 30),
    np.clip((Z - 60) / 20, 0, 1)
])

trap = getattr(np, "trapezoid", None) or np.trapz

COLORS = ["#3993b8", "#369b69", "#df9850"]

# ============================================================
# 3. FUNGSI INFERENSI
# ============================================================

def gaussian(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def infer_mamdani(ph, tds):

    if not np.isfinite([ph, tds]).all():
        raise ValueError("Input tidak valid.")

    if not 6.0 <= ph <= 6.8:
        raise ValueError("pH di luar domain model.")

    if not 400 <= tds <= 800:
        raise ValueError("TDS di luar domain model.")

    x = np.array([ph, tds])

    membership = gaussian(
        x[:, None], MU, SIGMA
    )

    firing = np.minimum(
        membership[0, :, None],
        membership[1, None, :]
    )

    aggregated = np.zeros_like(Z)

    rule_details = []

    for i in range(3):
        for j in range(3):

            alpha = firing[i, j]
            consequent = RULE[i, j]

            clipped = np.minimum(
                alpha, OUTPUTS[consequent]
            )

            aggregated = np.maximum(
                aggregated, clipped
            )

            rule_details.append({
                "Aturan": f"R{i*3+j+1:02d}",
                "pH": LABELS[i],
                "TDS": LABELS[j],
                "Konsekuen": LABELS[consequent],
                "Alpha": float(alpha)
            })

    area = trap(aggregated, Z)

    if area <= 0:
        raise ValueError("Tidak ada aktivasi aturan.")

    score = trap(
        Z * aggregated, Z
    ) / area

    output_membership = np.array([
        np.interp(score, Z, mf)
        for mf in OUTPUTS
    ])

    category = LABELS[
        np.argmax(output_membership)
    ]

    decision = (
        "Tidak Sesuai"
        if score >= THRESHOLD
        else "Sesuai"
    )

    return {
        "score": float(score),
        "category": category,
        "decision": decision,
        "membership": membership,
        "aggregated": aggregated,
        "rules": pd.DataFrame(rule_details),
        "firing": firing
    }


# ============================================================
# 4. SIDEBAR
# ============================================================

st.sidebar.title("🌱 Lettuce Intelligence")

st.sidebar.caption(
    "Sistem Pakar Hidroponik Selada"
)

page = st.sidebar.radio(
    "Navigasi",
    [
        "Dashboard",
        "Fungsi Keanggotaan",
        "Basis Aturan",
        "Evaluasi Model",
        "Tentang Penelitian"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Parameter Masukan")

ph = st.sidebar.slider(
    "Derajat Keasaman (pH)",
    min_value=6.0,
    max_value=6.8,
    value=6.4,
    step=0.01
)

tds = st.sidebar.slider(
    "Total Dissolved Solids (ppm)",
    min_value=400,
    max_value=800,
    value=750,
    step=1
)

st.sidebar.info(
    "Domain input dibatasi pada "
    "rentang dataset penelitian."
)

result = infer_mamdani(ph, tds)

# ============================================================
# 5. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("🌱 Lettuce Intelligence")

    st.subheader(
        "Hydroponic Nutrient Expert System"
    )

    st.caption(
        "Fuzzy C-Means • Gaussian Membership "
        "• Fuzzy Mamdani"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("pH Larutan", f"{ph:.2f}")
    c2.metric("TDS Larutan", f"{tds} ppm")
    c3.metric(
        "Indeks Ketidaksesuaian",
        f"{result['score']:.2f}"
    )

    left, right = st.columns([1, 1])

    with left:

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=result["score"],
            title={
                "text": "Indeks Ketidaksesuaian"
            },
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#235b43"},
                "steps": [
                    {
                        "range": [0, 33.33],
                        "color": "#bce3c4"
                    },
                    {
                        "range": [33.33, 66.67],
                        "color": "#f8e4a6"
                    },
                    {
                        "range": [66.67, 100],
                        "color": "#efb5b5"
                    }
                ],
                "threshold": {
                    "line": {
                        "color": "black",
                        "width": 4
                    },
                    "value": THRESHOLD
                }
            }
        ))

        fig.update_layout(height=330)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Interpretasi Hasil")

        if result["decision"] == "Sesuai":
            st.success(
                "Sesuai terhadap skenario acuan"
            )
        else:
            st.warning(
                "Tidak sesuai terhadap skenario acuan"
            )

        st.write(
            "Kategori fuzzy:",
            result["category"]
        )

        st.write(
            "Threshold keputusan:",
            round(THRESHOLD, 4)
        )

        dominant = result["rules"].loc[
            result["rules"]["Alpha"].idxmax()
        ]

        st.write(
            "Aturan dominan:",
            dominant["Aturan"]
        )

        st.write(
            "Kekuatan aktivasi:",
            round(dominant["Alpha"], 6)
        )

        if tds < TDS_RANGE[0]:
            st.info(
                "TDS berada di bawah batas bawah "
                "skenario referensi penelitian."
            )

        if min(
            result["membership"].max(axis=1)
        ) < 0.5:
            st.warning(
                "Low coverage: keanggotaan maksimum "
                "salah satu input kurang dari 0,5."
            )

    st.divider()

    st.subheader("Derajat Keanggotaan Input")

    membership_df = pd.DataFrame(
        result["membership"],
        columns=LABELS,
        index=["pH", "TDS"]
    )

    st.dataframe(
        membership_df.round(6),
        use_container_width=True
    )

    st.subheader("Aktivasi Sembilan Aturan")

    rule_fig = go.Figure(go.Bar(
        x=result["rules"]["Aturan"],
        y=result["rules"]["Alpha"],
        marker_color="#369b69"
    ))

    rule_fig.update_layout(
        yaxis_title="Derajat aktivasi",
        yaxis_range=[0, 1],
        height=350
    )

    st.plotly_chart(
        rule_fig,
        use_container_width=True
    )

    st.subheader("Agregasi dan Defuzzifikasi")

    fig_agg = go.Figure()

    fig_agg.add_trace(go.Scatter(
        x=Z,
        y=result["aggregated"],
        fill="tozeroy",
        name="Agregasi MAX",
        line=dict(color="#369b69")
    ))

    fig_agg.add_vline(
        x=result["score"],
        line_dash="dash",
        line_color="red",
        annotation_text="Centroid"
    )

    fig_agg.update_layout(
        xaxis_title="Indeks Ketidaksesuaian",
        yaxis_title="Derajat Keanggotaan",
        height=350
    )

    st.plotly_chart(
        fig_agg,
        use_container_width=True
    )

    st.subheader("Ekspor Hasil Simulasi")

    export_df = pd.DataFrame([{
        "ph": ph,
        "tds_ppm": tds,
        "index_ketidaksesuaian": result["score"],
        "kategori": result["category"],
        "keputusan": result["decision"],
        "threshold": THRESHOLD,
        "status": "LITERATURE_SCENARIO_EXPLORATORY"
    }])

    st.download_button(
        "Unduh Hasil Analisis CSV",
        data=export_df.to_csv(index=False),
        file_name="hasil_analisis_selada.csv",
        mime="text/csv"
    )

# ============================================================
# 6. FUNGSI KEANGGOTAAN
# ============================================================

elif page == "Fungsi Keanggotaan":

    st.title("Fungsi Keanggotaan Gaussian")

    for i, feature in enumerate(["pH", "TDS"]):

        domain = (
            np.linspace(6, 6.8, 500)
            if i == 0
            else np.linspace(400, 800, 500)
        )

        fig = go.Figure()

        for j, label in enumerate(LABELS):

            fig.add_trace(go.Scatter(
                x=domain,
                y=gaussian(
                    domain,
                    MU[i, j],
                    SIGMA[i, j]
                ),
                name=label,
                line=dict(color=COLORS[j])
            ))

        fig.add_vline(
            x=ph if i == 0 else tds,
            line_dash="dash"
        )

        fig.update_layout(
            title=f"Membership Gaussian {feature}",
            xaxis_title=feature,
            yaxis_title="Derajat Keanggotaan",
            yaxis_range=[0, 1.05]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Parameter Gaussian")

    parameter_rows = []

    for i, feature in enumerate(["pH", "TDS"]):
        for j, label in enumerate(LABELS):

            parameter_rows.append({
                "Variabel": feature,
                "Label": label,
                "Mu": MU[i, j],
                "Sigma": SIGMA[i, j]
            })

    st.dataframe(
        pd.DataFrame(parameter_rows),
        use_container_width=True
    )

    st.subheader("Fungsi Keanggotaan Output")

    fig_out = go.Figure()

    for i, label in enumerate(LABELS):

        fig_out.add_trace(go.Scatter(
            x=Z,
            y=OUTPUTS[i],
            name=label,
            line=dict(color=COLORS[i])
        ))

    st.plotly_chart(
        fig_out,
        use_container_width=True
    )

# ============================================================
# 7. BASIS ATURAN
# ============================================================

elif page == "Basis Aturan":

    st.title("Basis Pengetahuan Fuzzy")

    st.write(
        "Sembilan aturan dibentuk dari kombinasi "
        "tiga himpunan pH dan tiga himpunan TDS."
    )

    matrix = pd.DataFrame(
        [[LABELS[v] for v in row] for row in RULE],
        index=LABELS,
        columns=LABELS
    )

    matrix.index.name = "pH"
    matrix.columns.name = "TDS"

    st.dataframe(
        matrix,
        use_container_width=True
    )

    fig = go.Figure(go.Heatmap(
        z=RULE,
        x=LABELS,
        y=LABELS,
        text=matrix.to_numpy(),
        texttemplate="%{text}",
        colorscale=[
            [0, "#bce3c4"],
            [0.5, "#f8e4a6"],
            [1, "#efb5b5"]
        ],
        zmin=0,
        zmax=2,
        showscale=False
    ))

    fig.update_layout(
        xaxis_title="TDS",
        yaxis_title="pH"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Detail Aktivasi Aturan")

    st.dataframe(
        result["rules"],
        use_container_width=True
    )

    st.info(
        "Seluruh centroid pH berada dalam rentang "
        "acuan. Oleh karena itu, konsekuen aturan "
        "lebih dibedakan oleh kondisi TDS."
    )

# ============================================================
# 8. EVALUASI MODEL
# ============================================================

elif page == "Evaluasi Model":

    st.title("Evaluasi dan Validasi Model")

    st.caption(
        "Hasil eksperimen akhir Notebook 05"
    )

    a, b, c = st.columns(3)

    a.metric("Total Observasi", "3.169")
    b.metric("Data Latih", "2.533")
    c.metric("Data Uji", "636")

    a, b, c = st.columns(3)

    a.metric("ROC-AUC", "0.999944")
    b.metric("Accuracy", "99.69%")
    c.metric("F1-score", "99.81%")

    a, b, c = st.columns(3)

    a.metric("Precision", "99.81%")
    b.metric("Recall", "99.81%")
    c.metric("AP", "0.999990")

    st.subheader("Confusion Matrix")

    cm = np.array([
        [98, 1],
        [1, 536]
    ])

    fig = go.Figure(go.Heatmap(
        z=cm,
        x=["Sesuai", "Tidak Sesuai"],
        y=["Sesuai", "Tidak Sesuai"],
        text=cm,
        texttemplate="%{text}",
        colorscale="Greens"
    ))

    fig.update_layout(
        xaxis_title="Prediksi",
        yaxis_title="Label Referensi"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Confusion matrix diturunkan dari metrik "
        "dan distribusi label akhir."
    )

    st.warning(
        "Metrik mengukur keselarasan terhadap "
        "label referensi, bukan akurasi biologis."
    )

# ============================================================
# 9. TENTANG PENELITIAN
# ============================================================

elif page == "Tentang Penelitian":

    st.title("Tentang Penelitian")

    st.subheader(
        "Sistem Pakar Fuzzy Mamdani untuk "
        "Penilaian Indeks Ketidaksesuaian Kondisi "
        "Larutan Nutrisi Hidroponik Tanaman Selada "
        "Menggunakan Fuzzy C-Means dan "
        "Estimasi Parameter Gaussian"
    )

    st.markdown("""
    **Metodologi penelitian**

    1. Preprocessing dataset.
    2. Pengelompokan Fuzzy C-Means.
    3. Estimasi parameter Gaussian.
    4. Fuzzifikasi.
    5. Inferensi Mamdani MIN–MAX.
    6. Defuzzifikasi centroid.
    7. Evaluasi berbasis referensi.

    **Skenario rentang acuan**

    - pH: 5,6–7,0.
    - TDS: 740–1.200 ppm.

    **Keterbatasan**

    - Validasi biologis belum dilakukan.
    - Kalibrasi sensor TDS belum terverifikasi.
    - Model dibatasi pada domain dataset.
    - Evaluasi menggunakan label berbasis referensi.
    - GUI menggunakan rekonstruksi parameter model.
    """)

st.divider()

st.caption(
    "Lettuce Intelligence | Komputasi Lunak | "
    "Informatika Universitas Diponegoro | 2026"
)

