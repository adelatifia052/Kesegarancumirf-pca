from pathlib import Path
import pickle
import time
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from PIL import Image, ImageOps, ImageDraw
from skimage.feature import graycomatrix, graycoprops
from sklearn.metrics import confusion_matrix


# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="SquidFresh | Klasifikasi Kesegaran Cumi",
    page_icon="🦑",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "squidfresh_models.pkl"
CLASS_ORDER = ["Segar", "Tidak_Segar"]


# =========================================================
# TAMPILAN DAN CSS
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #123b49;
    --teal: #167487;
    --teal-light: #e8f4f5;
    --ink: #18343d;
    --muted: #647b82;
    --line: #e3ecee;
    --surface: #ffffff;
    --canvas: #f3f7f8;
}

/* Paksa font modern masuk, KECUALI elemen ikon Streamlit */
html, body, .stApp, button, input, select, textarea, label, p, h1, h2, h3, h4, li,
span:not([data-testid="stIconMaterial"]),
div:not([data-testid="stIconMaterial"]) {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.stApp {
    background: var(--canvas);
    color: var(--ink);
}
.block-container {
    max-width: 1320px;
    padding-top: 1.35rem;
    padding-bottom: 3rem;
}
[data-testid="stSidebar"] {
    background: #102f3a;
}
[data-testid="stSidebar"] * {
    color: #eef7f8;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #d1e2e5;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,.15);
}
.hero {
    position: relative;
    overflow: hidden;
    padding: 30px 34px;
    border-radius: 24px;
    color: white;
    background: linear-gradient(115deg, #103744 0%, #14596a 58%, #21899a 100%);
    box-shadow: 0 12px 32px rgba(17, 67, 80, .13);
    margin-bottom: 22px;
}
.hero:after {
    content: "🦑";
    position: absolute;
    right: 42px;
    top: 2px;
    font-size: 104px;
    opacity: .13;
    transform: rotate(-12deg);
}
.hero-kicker {
    color: #bfe4e8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.hero h1 {
    color: white;
    font-size: clamp(27px, 4vw, 38px);
    font-weight: 800;
    line-height: 1.15;
    margin: 0 0 8px 0;
}
.hero p {
    color: #e0f0f2;
    font-size: 14px;
    margin: 0;
    max-width: 720px;
}
.section-title {
    font-weight: 800;
    font-size: 21px;
    color: var(--navy);
    margin: 8px 0 4px 0;
}
.section-subtitle {
    color: var(--muted);
    font-size: 13.5px;
    margin-bottom: 14px;
}
.eyebrow {
    color: var(--teal);
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.panel {
    background: white;
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 5px 18px rgba(25, 66, 77, .035);
}
.metric-card {
    background: white;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 18px 20px;
    min-height: 104px;
    box-shadow: 0 5px 18px rgba(25, 66, 77, .035);
}
.metric-label {
    color: var(--muted);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .7px;
    text-transform: uppercase;
}
.metric-value {
    color: var(--navy);
    font-size: 27px;
    font-weight: 800;
    margin-top: 6px;
}
.prediction {
    border-radius: 17px;
    padding: 19px 20px;
    border: 1px solid;
    min-height: 142px;
}
.prediction-fresh {
    background: #eaf7f2;
    border-color: #c5e8d9;
    color: #17634c;
}
.prediction-notfresh {
    background: #fff4e9;
    border-color: #f0d7b9;
    color: #87551e;
}
.prediction-model {
    font-size: 12.5px;
    font-weight: 700;
    opacity: .8;
}
.prediction-label {
    font-size: 25px;
    font-weight: 800;
    margin: 8px 0 4px;
}
.prediction-note {
    font-size: 12.5px;
    opacity: .85;
}
/* Rapatkan jarak & perbesar sedikit biar enak dibaca */
.info-strip {
    background: #eaf3f5;
    border: 1px solid #d6e8eb;
    color: #315d68;
    padding: 14px 16px;
    border-radius: 14px;
    font-size: 13px;
    line-height: 1.55;
    margin-top: -6px !important;
}
div[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 5px 18px rgba(25, 66, 77, .035);
    margin-bottom: 0px !important;
}
/* Efek timbul saat mouse diarahkan ke kotak upload */
div[data-testid="stFileUploader"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 14px 34px rgba(18, 59, 73, 0.14);
    border-color: #167487;
}
/* Bikin tombol Upload di dalamnya lebih berwarna & tegas */
div[data-testid="stFileUploader"] button {
    background-color: #167487 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 8px 18px !important;
}

div[data-testid="stFileUploader"] button:hover {
    background-color: #104b5a !important;
}

div[data-testid="stFileUploader"] section {
    border: none !important;
    background: #f8fafc !important;
    border-radius: 12px;
}
.stButton > button {
    border-radius: 11px;
    border: 1px solid #176477;
    background: #176477;
    color: white;
    font-weight: 700;
    min-height: 42px;
}
.stButton > button:hover {
    background: #104b5a;
    border-color: #104b5a;
    color: white;
}
div[data-testid="stTabs"] button {
    font-weight: 700;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #126477;
}
div[data-testid="stExpander"] {
    border: 1px solid var(--line);
    border-radius: 13px;
    background: white;
}
.small-note {
    color: var(--muted);
    font-size: 11.5px;
    line-height: 1.6;
}
.footer {
    border-top: 1px solid var(--line);
    margin-top: 28px;
    padding-top: 16px;
    color: #819399;
    font-size: 11.5px;
    text-align: center;
}
hr {
    margin: 1.2rem 0 !important;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# FUNGSI BANTU
# =========================================================
def section_heading(title, subtitle=None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def display_label(label):
    return str(label).replace("_", " ")


def prediction_card(model_name, prediction):
    is_fresh = prediction == "Segar"
    css_class = "prediction-fresh" if is_fresh else "prediction-notfresh"
    symbol = "✓" if is_fresh else "!"
    st.markdown(
        f"""
        <div class="prediction {css_class}">
            <div class="prediction-model">{model_name}</div>
            <div class="prediction-label">{symbol} {display_label(prediction)}</div>
            <div class="prediction-note">Hasil prediksi berdasarkan fitur citra</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def extract_glcm(image):
    """Ekstraksi 4 fitur GLCM (4 level) dan 3 rerata kanal HSV [0,1]."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    rgb.thumbnail((512, 512))
    gray_array = np.asarray(rgb.convert("L"), dtype=np.uint8)
    quantized = (gray_array // 64).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=4,
        symmetric=True,
        normed=True
    )
    glcm_names = ["contrast", "correlation", "energy", "homogeneity"]
    glcm_features = [float(np.mean(graycoprops(glcm, prop))) for prop in glcm_names]

    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
    hsv_features = [float(np.mean(hsv[:, :, i])) for i in range(3)]
    features = np.asarray(glcm_features + hsv_features, dtype=float)
    glcm_mean = np.mean(glcm[:, :, 0, :], axis=2)
    return features, gray_array, quantized, glcm_mean


def make_glcm_figure(matrix):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    heatmap = ax.imshow(matrix, cmap="GnBu")
    ax.set_title("Matriks GLCM rata-rata", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Piksel tetangga")
    ax.set_ylabel("Piksel acuan")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.tick_params(labelsize=8)
    fig.colorbar(heatmap, ax=ax, label="Probabilitas", fraction=.046, pad=.04)
    fig.tight_layout()
    return fig


def make_feature_chart(feature_df):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(
        feature_df["Nama Fitur"],
        feature_df["Nilai"],
        color=( ["#176477", "#3b8c91", "#75b8ad", "#b3d8c9", "#8db9c4", "#a5c7bd", "#c4d9d2"] * 2 )[:len(feature_df)],
        width=.62
    )
    ax.set_ylabel("Nilai fitur")
    ax.set_title("Nilai fitur GLCM + HSV", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.3f}",
            (bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8
        )
    fig.tight_layout()
    return fig


def make_metrics_chart(metrics):
    names = ["Accuracy", "Precision", "Recall", "F1-score"]
    rf_values = [metrics["rf"][key] * 100 for key in ["accuracy", "precision", "recall", "f1"]]
    pca_values = [metrics["pca_rf"][key] * 100 for key in ["accuracy", "precision", "recall", "f1"]]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="Random Forest",
        x=names,
        y=rf_values,
        text=[f"<b>{v:.1f}%</b>" for v in rf_values],
        textposition="outside",
        textfont=dict(size=12, color="#123b49"),
        marker=dict(color="#167487", line=dict(width=0)),
        hovertemplate="<b>Random Forest</b><br>%{x}: %{y:.2f}%<extra></extra>",
    ))

    fig.add_trace(go.Bar(
        name="PCA–Random Forest",
        x=names,
        y=pca_values,
        text=[f"<b>{v:.1f}%</b>" for v in pca_values],
        textposition="outside",
        textfont=dict(size=12, color="#315d68"),
        marker=dict(color="#80b9ad", line=dict(width=0)),
        hovertemplate="<b>PCA–Random Forest</b><br>%{x}: %{y:.2f}%<extra></extra>",
    ))

    fig.update_layout(
        title=dict(
            text="<b>Perbandingan Performa Model</b>",
            font=dict(size=16, color="#123b49"),
            x=0.02,
            xanchor="left",
        ),
        barmode="group",
        bargap=0.28,
        bargroupgap=0.08,
        yaxis=dict(
            title=dict(text="Nilai (%)", font=dict(size=12, color="#647b82")),
            range=[0, 112],
            gridcolor="#e3ecee",
            tickfont=dict(size=11, color="#647b82"),
            zerolinecolor="#d0dde0",
        ),
        xaxis=dict(
            tickfont=dict(size=12, color="#18343d"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=12, color="#18343d"),
        ),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        height=390,
        margin=dict(l=50, r=25, t=70, b=40),
    )
    return fig


def normalize_class_value(value):
    """Menyamakan variasi penulisan label kelas tanpa mengubah label numerik."""
    if isinstance(value, (str, np.str_)):
        cleaned = " ".join(str(value).strip().lower().replace("_", " ").replace("-", " ").split())
        if cleaned == "segar":
            return "Segar"
        if cleaned in {"tidak segar", "tidakfresh", "not fresh"}:
            return "Tidak_Segar"
        return str(value).strip()
    return value


def normalize_class_array(values):
    return np.asarray([normalize_class_value(value) for value in np.asarray(values).ravel()])


def make_confusion_matrix_figure(y_true, y_pred, title):
    """Membuat confusion matrix dari label aktual yang benar-benar tersedia."""
    y_true = normalize_class_array(y_true)
    y_pred = normalize_class_array(y_pred)

    # Urutan kelas penelitian dipakai jika label berbentuk nama kelas.
    observed = list(dict.fromkeys(list(y_true) + list(y_pred)))
    if set(observed).issubset(set(CLASS_ORDER)):
        labels = [label for label in CLASS_ORDER if label in observed]
    else:
        # Untuk label numerik/encoding, tampilkan label aslinya agar tidak
        # menghilangkan data akibat pemaksaan nama kelas yang tidak cocok.
        labels = observed

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    display_names = [display_label(label) for label in labels]

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    image = ax.imshow(matrix, cmap="GnBu")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(display_names)
    ax.set_yticklabels(display_names)
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col, row, str(matrix[row, col]),
                ha="center", va="center",
                color="white" if matrix[row, col] > threshold else "#18343d",
                fontsize=13, fontweight="bold"
            )
    fig.colorbar(image, ax=ax, fraction=.046, pad=.04)
    fig.tight_layout()
    return fig


# =========================================================
# MEMUAT DAN MEMERIKSA MODEL FINAL
# =========================================================
@st.cache_resource
def load_model(path, modified_time):
    """Memuat model dan memperbarui cache jika file model berubah."""
    with open(path, "rb") as file:
        return pickle.load(file)


if not MODEL_PATH.is_file():
    st.error(f"File model tidak ditemukan: {MODEL_PATH}")
    st.info(
        "Pastikan file squidfresh_models.pkl berada di folder models "
        "yang sejajar dengan app.py."
    )
    st.stop()

try:
    bundle = load_model(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime_ns
    )
except Exception as error:
    st.error(f"Model tidak dapat dibaca: {error}")
    st.stop()


# Pemeriksaan kelengkapan komponen bundle hasil training.
required_keys = {
    "rf",
    "scaler",
    "pca",
    "pca_rf",
    "metrics",
    "mcnemar",
    "feature_names",
    "pca_variance",
    "pca_n_components",
    "y_test",
    "pred_rf",
    "pred_pca",
}
missing_keys = required_keys.difference(bundle.keys())

if missing_keys:
    st.error(
        "Struktur bundle model belum lengkap. Komponen yang belum tersedia: "
        + ", ".join(sorted(missing_keys))
    )
    st.stop()

model_bundle = bundle


# Pemeriksaan nama dan urutan tujuh fitur masukan.
EXPECTED_FEATURE_NAMES = [
    "contrast",
    "correlation",
    "energy",
    "homogeneity",
    "mean_hue",
    "mean_saturation",
    "mean_value",
]

feature_names = list(model_bundle["feature_names"])
if feature_names != EXPECTED_FEATURE_NAMES:
    st.error(
        "Urutan atau nama fitur pada model tidak sesuai dengan ekstraksi fitur aplikasi. "
        f"Fitur pada model: {feature_names}"
    )
    st.stop()


# Informasi komponen dan varians PCA yang tersimpan saat training.
pca_components = int(model_bundle["pca_n_components"])
pca_variance_values = model_bundle["pca_variance"]

if len(pca_variance_values) != pca_components:
    st.error(
        "Jumlah nilai varians PCA tidak sesuai dengan jumlah komponen PCA."
    )
    st.stop()

pca_variance = float(sum(pca_variance_values)) * 100

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown(
        """
        <div style="padding:8px 2px 16px">
            <div style="font-size:31px">🦑</div>
            <div style="font-family:Manrope;font-size:22px;font-weight:800;color:white">SquidFresh</div>
            <div style="font-size:11px;color:#b8d2d7">Sistem klasifikasi kesegaran cumi</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.divider()
    st.markdown("**PANDUAN PENGGUNAAN**")
    st.markdown(
        """
        1. Unggah foto cumi.
        2. Periksa citra dan fitur GLCM + HSV.
        3. Lihat prediksi dua model.
        4. Bandingkan performa penelitian.
        """
    )
    st.divider()
    st.markdown("**METODE PENELITIAN**")
    st.caption("Ekstraksi fitur: GLCM 4 fitur + HSV 3 fitur (7 fitur)")
    st.caption("Model 1: Random Forest")
    st.caption("Model 2: PCA + Random Forest")
    st.caption(
        f"Reduksi PCA: 7 fitur menjadi {pca_components} komponen"
    )
    st.caption(
        f"Varians kumulatif PCA: {pca_variance:.2f}%"
    )
    st.divider()
    st.markdown(
        '<div class="small-note">Aplikasi demonstrasi penelitian klasifikasi kesegaran cumi berbasis citra digital.</div>',
        unsafe_allow_html=True
    )


# =========================================================
# HEADER
# =========================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Sistem analisis citra digital</div>
        <h1>Perbandingan Kinerja Random Forest dan PCA-Random Forest dalam Klasifikasi Kesegaran Cumi</h1>
        <p>
            Unggah citra cumi untuk mengekstraksi 4 fitur tekstur GLCM dan 3 fitur warna HSV,
            kemudian membandingkan hasil klasifikasi Random Forest dengan PCA–Random Forest.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# AREA UNGGAH
# =========================================================
@st.dialog("Unggah Foto Cumi")
def upload_dialog():
    file = st.file_uploader(
        "Pilih citra cumi",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Format yang didukung: JPG, JPEG, PNG, BMP, dan WEBP."
    )
    if file is not None:
        st.session_state["uploaded_file"] = file
        st.rerun()

section_heading(
    "Mulai analisis",
    "Pilih satu citra cumi yang ingin dianalisis."
)

upload_col, guide_col = st.columns([1.45, 1], gap="large")

with upload_col:
    if st.button("📤 Unggah foto cumi", use_container_width=True):
        upload_dialog()

    uploaded = st.session_state.get("uploaded_file")
    if uploaded is not None:
        st.success(f"File terpilih: {uploaded.name}")
        st.image(uploaded, width=180, caption="Pratinjau citra yang diunggah")
          
    if not uploaded:
        st.markdown(
            """
            <div class="info-strip" style="margin-top:16px">
                <b>Belum ada citra yang diunggah.</b>
                Setelah foto dipilih, hasil analisis, prediksi kedua model, dan visualisasi fitur akan ditampilkan di bawah.
            </div>
            """,
            unsafe_allow_html=True
        )
with guide_col:
    st.markdown(
        """
        <div class="panel" style="height:100%">
            <div class="eyebrow">Informasi analisis</div>
            <h3 style="font-family:Manrope;color:#123b49;margin:8px 0">Apa yang dianalisis?</h3>
            <p style="font-size:13px;color:#60777e;line-height:1.7;margin-bottom:12px">
                 Sistem mengekstraksi empat fitur tekstur GLCM dan tiga fitur warna
    HSV. Random Forest menggunakan tujuh fitur secara langsung,
    sedangkan PCA-Random Forest melakukan standardisasi dan reduksi
    tujuh fitur menjadi komponen utama sebelum klasifikasi.
            </p>
            <div style="display:flex;gap:7px;flex-wrap:wrap">
                <span style="background:#e8f4f5;color:#176477;padding:6px 10px;border-radius:20px;font-size:11px;font-weight:700">Contrast</span>
                <span style="background:#e8f4f5;color:#176477;padding:6px 10px;border-radius:20px;font-size:11px;font-weight:700">Correlation</span>
                <span style="background:#e8f4f5;color:#176477;padding:6px 10px;border-radius:20px;font-size:11px;font-weight:700">Energy</span>
                <span style="background:#e8f4f5;color:#176477;padding:6px 10px;border-radius:20px;font-size:11px;font-weight:700">Homogeneity</span>
                <span style="background:#f0f5ed;color:#476b45;padding:6px 10px;border-radius:20px;font-size:11px;font-weight:700">Mean Hue</span>
                <span style="background:#f0f5ed;color:#476b45;padding:6px 10px;border-radius:20px;font-size:11px;font-weight:700">Mean Saturation</span>
                <span style="background:#f0f5ed;color:#476b45;padding:6px 10px;border-radius:20px;font-size:11px;font-weight:700">Mean Value</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# ANALISIS CITRA DAN PREDIKSI
# =========================================================
if uploaded:
    uploaded_bytes = uploaded.getvalue()
    current_image_hash = hashlib.sha256(uploaded_bytes).hexdigest()
    if st.session_state.get("timing_image_hash") != current_image_hash:
        st.session_state.pop("timing_result", None)
        st.session_state["timing_image_hash"] = current_image_hash

    try:
        image = Image.open(uploaded)
        image = ImageOps.exif_transpose(image).convert("RGB")
        features, gray, quantized, glcm_matrix = extract_glcm(image)
    except Exception as error:
        st.error(f"Citra tidak dapat diproses: {error}")
        st.stop()

    selected_features = features
    if len(selected_features) != len(feature_names):
        st.error(
            f"Jumlah fitur citra ({len(selected_features)}) tidak sesuai dengan model "
            f"({len(feature_names)}). Periksa kembali ekstraksi fitur."
        )
        st.stop()
    x = selected_features.reshape(1, -1)

    # Prediksi dua model pada skenario fitur yang sedang dipilih.
    try:
        pred_rf = model_bundle["rf"].predict(x)[0]
        x_scaled = model_bundle["scaler"].transform(x)
        x_pca = model_bundle["pca"].transform(x_scaled)
        pred_pca = model_bundle["pca_rf"].predict(x_pca)[0]
    except Exception as error:
        st.error(f"Proses prediksi gagal. Periksa kesesuaian fitur model dan aplikasi: {error}")
        st.stop()

    st.divider()
    section_heading("Hasil klasifikasi", "Perbandingan prediksi dari dua pendekatan klasifikasi pada citra yang sama.")

    result1, result2 = st.columns(2, gap="large")
    with result1:
        prediction_card("MODEL 01 · RANDOM FOREST", pred_rf)
    with result2:
        prediction_card("MODEL 02 · PCA–RANDOM FOREST", pred_pca)

    if pred_rf == pred_pca:
        st.success(
            f"Kedua model menghasilkan prediksi yang sama: **{display_label(pred_rf)}**."
        )
    else:
        st.warning(
            "Kedua model menghasilkan prediksi berbeda. Perbedaan ini menunjukkan "
            "bahwa representasi fitur setelah reduksi dimensi PCA dapat memengaruhi hasil klasifikasi."
        )

    # Probabilitas prediksi.
    with st.expander("Lihat probabilitas prediksi kedua model"):
        try:
            prob_rf = model_bundle["rf"].predict_proba(x)[0]
            prob_pca = model_bundle["pca_rf"].predict_proba(x_pca)[0]
            classes_rf = [display_label(value) for value in model_bundle["rf"].classes_]
            classes_pca = [display_label(value) for value in model_bundle["pca_rf"].classes_]

            prob_df = pd.DataFrame({
                "Kategori": classes_rf,
                "Random Forest": prob_rf
            })
            pca_map = dict(zip(classes_pca, prob_pca))
            prob_df["PCA–Random Forest"] = prob_df["Kategori"].map(pca_map)
            st.dataframe(
                prob_df.style.format({
                    "Random Forest": "{:.2%}",
                    "PCA–Random Forest": "{:.2%}"
                }),
                hide_index=True,
                use_container_width=True
            )
            st.caption("Probabilitas merupakan keluaran model, bukan persentase kesegaran pangan yang terukur secara langsung.")
        except Exception:
            st.caption("Model tidak menyediakan probabilitas prediksi untuk ditampilkan.")

    # Tab analisis.
    st.divider()
    section_heading("Eksplorasi citra", "Lihat tahapan pengolahan citra dan karakteristik tekstur yang digunakan sistem.")

    tab_visual, tab_augment, tab_glcm, tab_features = st.tabs([
        "🖼️ Citra",
        "🔄 Augmentasi",
        "▦ GLCM",
        "📊 Fitur tekstur"
    ])

    with tab_visual:
        col_original, col_gray = st.columns(2, gap="large")
        with col_original:
            st.markdown("**Citra asli**")
            st.image(image, use_container_width=True)
        with col_gray:
            st.markdown("**Citra grayscale**")
            st.image(gray, clamp=True, use_container_width=True)
        st.caption(
            f"Resolusi citra yang diproses untuk ekstraksi GLCM: "
            f"{gray.shape[1]} × {gray.shape[0]} piksel."
        )

    with tab_augment:
        st.markdown("**Variasi rotasi citra**")
        st.caption(
            "Contoh visual rotasi 45°, 90°, dan 135°. Pada penelitian, augmentasi diterapkan "
            "pada data latih sesuai proses dalam train_model.py."
        )
        preview = image.copy()
        preview.thumbnail((512, 512))
        augmented = [
            ("Asli · 0°", preview),
            ("Rotasi · 45°", preview.rotate(45, resample=Image.Resampling.BICUBIC, expand=False)),
            ("Rotasi · 90°", preview.rotate(90, resample=Image.Resampling.BICUBIC, expand=False)),
            ("Rotasi · 135°", preview.rotate(135, resample=Image.Resampling.BICUBIC, expand=False))
        ]
        aug_cols = st.columns(4, gap="medium")
        for col, (label, aug_image) in zip(aug_cols, augmented):
            with col:
                st.markdown(f"**{label}**")
                st.image(aug_image, use_container_width=True)

    with tab_glcm:
        glcm_col1, glcm_col2 = st.columns(2, gap="large")
        with glcm_col1:
            st.markdown("**Kuantisasi 4 tingkat keabuan**")
            st.image(quantized * 85, clamp=True, use_container_width=True)
            st.caption("Nilai grayscale dikelompokkan menjadi empat tingkat keabuan (0-3).")
        with glcm_col2:
            st.markdown("**Matriks GLCM rata-rata**")
            glcm_fig = make_glcm_figure(glcm_matrix)
            st.pyplot(glcm_fig, use_container_width=True)
            plt.close(glcm_fig)
        st.caption(
            "GLCM dihitung pada jarak 1 piksel dengan empat arah sudut: 0°, 45°, 90°, dan 135°."
        )

    with tab_features:
        display_feature_names = {
            "contrast": "Contrast", "correlation": "Correlation",
            "energy": "Energy", "homogeneity": "Homogeneity",
            "mean_hue": "Mean Hue", "mean_saturation": "Mean Saturation",
            "mean_value": "Mean Value"
        }
        feature_df = pd.DataFrame({
            "Nama Fitur": [display_feature_names[name] for name in feature_names],
            "Nilai": selected_features
        })
        feature_col1, feature_col2 = st.columns([0.85, 1.35], gap="medium")
        with feature_col1:
            st.markdown("**Nilai fitur hasil ekstraksi**")
            st.dataframe(
                feature_df.style.format({"Nilai": "{:.6f}"}),
                hide_index=True,
                use_container_width=True
            )
        with feature_col2:
            feature_fig = make_feature_chart(feature_df)
            ax = feature_fig.axes[0]
            ax.tick_params(axis="x", rotation=25)
            plt.setp(ax.get_xticklabels(), ha="right", fontsize=9)
            feature_fig.tight_layout()
            st.pyplot(feature_fig, use_container_width=True)
            plt.close(feature_fig)


# =========================================================
# PENGUKURAN WAKTU INFERENSI
# =========================================================
if uploaded:
    st.divider()
    section_heading(
        "Perbandingan waktu inferensi",
        "Ukur waktu prediksi kedua model pada citra yang sama. Pengukuran PCA–RF mencakup transformasi StandardScaler, PCA, dan prediksi."
    )

    timing_col1, timing_col2 = st.columns([1, 1.5], gap="large")
    with timing_col1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Pengaturan pengukuran**")
        repeat_count = st.number_input(
            "Jumlah pengulangan",
            min_value=5,
            max_value=100,
            value=20,
            step=5,
            key="repeat_count"
        )
        st.caption("Pemanasan model dilakukan 3 kali sebelum pengukuran.")
        run_timing = st.button("▶ Mulai pengukuran", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with timing_col2:
        st.markdown(
            """
            <div class="info-strip">
                <b>Catatan pengukuran</b><br>
                Waktu yang ditampilkan adalah waktu inferensi, bukan waktu pelatihan model.
                Ekstraksi fitur GLCM tidak termasuk dalam pengukuran ini.
                Hasil dapat dipengaruhi spesifikasi perangkat dan beban sistem.
            </div>
            """,
            unsafe_allow_html=True
        )

    if run_timing:
        warmup_count = 3
        for _ in range(warmup_count):
            model_bundle["rf"].predict(x)
            warm_scaled = model_bundle["scaler"].transform(x)
            warm_pca = model_bundle["pca"].transform(warm_scaled)
            model_bundle["pca_rf"].predict(warm_pca)

        rf_times = []
        pca_times = []
        progress = st.progress(0)
        status = st.empty()
        live_chart = st.empty()

        for index in range(int(repeat_count)):
            # Urutan model dibuat bergantian untuk mengurangi bias urutan pengukuran.
            if index % 2 == 0:
                start = time.perf_counter()
                model_bundle["rf"].predict(x)
                rf_elapsed = (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                scaled = model_bundle["scaler"].transform(x)
                transformed = model_bundle["pca"].transform(scaled)
                model_bundle["pca_rf"].predict(transformed)
                pca_elapsed = (time.perf_counter() - start) * 1000
            else:
                start = time.perf_counter()
                scaled = model_bundle["scaler"].transform(x)
                transformed = model_bundle["pca"].transform(scaled)
                model_bundle["pca_rf"].predict(transformed)
                pca_elapsed = (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                model_bundle["rf"].predict(x)
                rf_elapsed = (time.perf_counter() - start) * 1000

            rf_times.append(rf_elapsed)
            pca_times.append(pca_elapsed)

            live_df = pd.DataFrame({
                "Random Forest": rf_times,
                "PCA–Random Forest": pca_times
            }, index=range(1, index + 2))
            live_df.index.name = "Pengulangan"
            live_chart.line_chart(live_df, height=260)
            progress.progress((index + 1) / int(repeat_count))
            status.caption(f"Pengukuran {index + 1} dari {int(repeat_count)}...")
            time.sleep(.04)

        st.session_state["timing_result"] = {
            "rf": rf_times,
            "pca_rf": pca_times
        }
        status.success("Pengukuran waktu inferensi selesai.")

    timing_result = st.session_state.get("timing_result")
    if timing_result:
        rf_avg = float(np.mean(timing_result["rf"]))
        pca_avg = float(np.mean(timing_result["pca_rf"]))
        rf_median = float(np.median(timing_result["rf"]))
        pca_median = float(np.median(timing_result["pca_rf"]))

        time_col1, time_col2, time_col3 = st.columns(3)
        with time_col1:
            metric_card("Rata-rata RF", f"{rf_avg:.3f} ms")
        with time_col2:
            metric_card("Rata-rata PCA–RF", f"{pca_avg:.3f} ms")
        with time_col3:
            if pca_avg < rf_avg:
                difference = ((rf_avg - pca_avg) / rf_avg) * 100 if rf_avg else 0
                metric_card("Selisih rata-rata", f"PCA–RF lebih cepat {difference:.1f}%")
            elif rf_avg < pca_avg:
                difference = ((pca_avg - rf_avg) / pca_avg) * 100 if pca_avg else 0
                metric_card("Selisih rata-rata", f"RF lebih cepat {difference:.1f}%")
            else:
                metric_card("Selisih rata-rata", "Hampir sama")

        timing_df = pd.DataFrame({
            "Random Forest": timing_result["rf"],
            "PCA–Random Forest": timing_result["pca_rf"]
        }, index=range(1, len(timing_result["rf"]) + 1))
        timing_df.index.name = "Pengulangan"

        st.markdown("**Grafik perubahan waktu pada setiap pengulangan**")
        st.line_chart(timing_df, height=300)
        st.caption(
            f"Median waktu: RF {rf_median:.3f} ms · PCA–RF {pca_median:.3f} ms. "
            "Perbandingan ini berlaku untuk pengukuran inferensi pada perangkat dan citra yang digunakan."
        )

        with st.expander("Lihat tabel seluruh pengukuran"):
            st.dataframe(
                timing_df.style.format("{:.4f} ms"),
                use_container_width=True
            )


# =========================================================
# EVALUASI MODEL PENELITIAN
# =========================================================
st.divider()
section_heading(
    "Evaluasi model penelitian",
    "Metrik evaluasi dari data uji yang tersimpan saat proses pelatihan model."
)

if "metrics" in model_bundle and all(key in model_bundle["metrics"] for key in ["rf", "pca_rf"]):
    metrics = model_bundle["metrics"]

    eval_tab1, eval_tab2, eval_tab3 = st.tabs(["📈 Ringkasan metrik", "📋 Detail angka", "🎯 Confusion matrix & McNemar"])

    with eval_tab1:
        for model_key, model_title in [
            ("rf", "Random Forest"),
            ("pca_rf", "PCA–Random Forest")
        ]:
            st.markdown(f"**{model_title}**")
            metric_cols = st.columns(4)
            for col, metric_key, label in zip(
                metric_cols,
                ["accuracy", "precision", "recall", "f1"],
                ["Accuracy", "Precision", "Recall", "F1-score"]
            ):
                with col:
                    metric_card(label, f"{metrics[model_key][metric_key]:.2%}")
            st.write("")

        comparison_fig = make_metrics_chart(metrics)
        st.plotly_chart(comparison_fig, use_container_width=True, config={"displayModeBar": False})
    with eval_tab2:
        detail_df = pd.DataFrame([
            {
                "Model": "Random Forest",
                "Accuracy": metrics["rf"]["accuracy"],
                "Precision": metrics["rf"]["precision"],
                "Recall": metrics["rf"]["recall"],
                "F1-score": metrics["rf"]["f1"]
            },
            {
                "Model": "PCA–Random Forest",
                "Accuracy": metrics["pca_rf"]["accuracy"],
                "Precision": metrics["pca_rf"]["precision"],
                "Recall": metrics["pca_rf"]["recall"],
                "F1-score": metrics["pca_rf"]["f1"]
            }
        ])
        st.dataframe(
            detail_df.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-score": "{:.2%}"
            }),
            hide_index=True,
            use_container_width=True
        )
        st.caption(
            "Nilai metrik diambil dari evaluasi data uji pada saat training. "
            "Prediksi satu citra yang diunggah tidak mengubah nilai evaluasi tersebut."
        )

    with eval_tab3:
        if all(key in bundle for key in ["y_test", "pred_rf", "pred_pca"]):
            y_true = normalize_class_array(model_bundle["y_test"])
            y_rf = normalize_class_array(model_bundle["pred_rf"])
            y_pca = normalize_class_array(model_bundle["pred_pca"])

            if not (len(y_true) == len(y_rf) == len(y_pca)):
                st.error(
                    "Jumlah data aktual dan hasil prediksi tidak sama. "
                    "Jalankan ulang training agar y_test, pred_rf, dan pred_pca berasal "
                    "dari pembagian data uji yang sama."
                )
                st.stop()

            st.caption(f"Jumlah data uji yang dievaluasi: {len(y_true)} citra.")

            cm_col1, cm_col2 = st.columns(2, gap="large")
            with cm_col1:
                st.markdown("**Confusion matrix — Random Forest**")
                cm_rf_fig = make_confusion_matrix_figure(
                    y_true, y_rf, "Random Forest"
                )
                st.pyplot(cm_rf_fig, use_container_width=True)
                plt.close(cm_rf_fig)

            with cm_col2:
                st.markdown("**Confusion matrix — PCA–Random Forest**")
                cm_pca_fig = make_confusion_matrix_figure(
                    y_true, y_pca, "PCA–Random Forest"
                )
                st.pyplot(cm_pca_fig, use_container_width=True)
                plt.close(cm_pca_fig)

            correct_rf = y_rf == y_true
            correct_pca = y_pca == y_true
            both_correct = int(np.sum(correct_rf & correct_pca))
            rf_only = int(np.sum(correct_rf & ~correct_pca))
            pca_only = int(np.sum(~correct_rf & correct_pca))
            both_wrong = int(np.sum(~correct_rf & ~correct_pca))

            st.markdown("**Ringkasan pasangan hasil prediksi**")
            pair_df = pd.DataFrame({
                "Kondisi": [
                    "Kedua model benar",
                    "Hanya RF yang benar",
                    "Hanya PCA–RF yang benar",
                    "Kedua model salah"
                ],
                "Jumlah data": [
                    both_correct, rf_only, pca_only, both_wrong
                ]
            })
            st.dataframe(pair_df, hide_index=True, use_container_width=True)

            try:
                from scipy.stats import binomtest

                # Gunakan hasil McNemar yang dihitung dan disimpan saat training.
                # Fallback menjaga kompatibilitas jika bundle lama belum menyimpan hasilnya.
                mcnemar_result = bundle.get("mcnemar")
                if not isinstance(mcnemar_result, dict):
                    discordant = rf_only + pca_only
                    p_value = (
                        float(binomtest(
                            min(rf_only, pca_only), n=discordant, p=0.5,
                            alternative="two-sided"
                        ).pvalue)
                        if discordant > 0 else 1.0
                    )
                    chi_square_cc = (
                        float(max(0, abs(rf_only - pca_only) - 1) ** 2 / discordant)
                        if discordant > 0 else 0.0
                    )
                    mcnemar_result = {
                        "alpha": 0.05,
                        "rf_only_correct": rf_only,
                        "pca_rf_only_correct": pca_only,
                        "discordant_pairs": discordant,
                        "chi_square_cc": chi_square_cc,
                        "p_value_exact": p_value,
                        "decision": "H0 ditolak" if p_value < 0.05 else "H0 tidak ditolak"
                    }

                p_value = float(mcnemar_result["p_value_exact"])
                alpha = float(mcnemar_result.get("alpha", 0.05))
                chi_square_cc = float(mcnemar_result.get("chi_square_cc", 0.0))

                st.markdown("**Uji McNemar (exact binomial)**")
                mc_cols = st.columns(3)
                with mc_cols[0]:
                    metric_card("Chi-square (koreksi kontinuitas)", f"{chi_square_cc:.4f}")
                with mc_cols[1]:
                    metric_card("P-value exact", f"{p_value:.5f}")
                with mc_cols[2]:
                    metric_card(
                        "Keputusan",
                        "H0 ditolak" if p_value < alpha else "H0 tidak ditolak"
                    )

                st.caption(
                    f"α = {alpha:.2f} · Hanya RF benar: {mcnemar_result.get('rf_only_correct', rf_only)} "
                    f"· Hanya PCA–RF benar: {mcnemar_result.get('pca_rf_only_correct', pca_only)} "
                    f"· Pasangan tidak selaras: {mcnemar_result.get('discordant_pairs', rf_only + pca_only)}."
                )

                if p_value < alpha:
                    st.success(
                        "H0 ditolak. Terdapat perbedaan tingkat kesalahan yang signifikan "
                        "secara statistik antara kedua model pada data uji yang sama."
                    )
                else:
                    st.info(
                        "H0 tidak ditolak. Belum terdapat bukti yang cukup bahwa perbedaan "
                        "tingkat kesalahan kedua model signifikan secara statistik."
                    )
                st.caption(
                    "Uji McNemar membandingkan pasangan prediksi yang berbeda: data yang hanya "
                    "benar pada RF dan data yang hanya benar pada PCA–RF. Uji ini tidak menguji "
                    "signifikansi setiap metrik secara terpisah."
                )
            except Exception as error:
                st.warning(f"Uji McNemar tidak dapat ditampilkan: {error}")
        else:
            st.info(
                "Confusion matrix dan Uji McNemar memerlukan data y_test, pred_rf, dan pred_pca "
                "yang disimpan di dalam bundle model. Jalankan ulang training jika data tersebut "
                "belum tersedia."
            )
else:
    st.info(
        "Metrik evaluasi belum tersedia di dalam file model. "
        "Pastikan proses training menyimpan bagian `metrics` ke dalam bundle model."
    )


# =========================================================
# CATATAN DAN FOOTER
# =========================================================
st.markdown(
    """
    <div class="info-strip" style="margin-top:24px">
        <b>Batasan sistem:</b> Hasil klasifikasi merupakan alat bantu berdasarkan karakteristik
        visual citra. Sistem ini bukan pengujian laboratorium dan tidak menjamin keamanan pangan.
        Penilaian tidak mencakup aroma, kandungan kimia, maupun kondisi bagian cumi yang tidak
        terlihat pada foto.
    </div>
    <div class="footer">
        SquidFresh · Klasifikasi Kesegaran Cumi Berbasis GLCM + HSV, Random Forest, dan PCA
    </div>
    """,
    unsafe_allow_html=True
)
