import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import numpy as np
import cv2
import torch
from PIL import Image
import pandas as pd
import io
from datetime import datetime

from qc.anomaly import AnomalyKNN, extract_feature, _build_backbone
from qc.dip import preprocess, segment_defects

# --- 1. PAGE CONFIG ---
st.set_page_config(
    layout="wide",
    page_title="AI Visual QC Inspector",
    page_icon="🔬"
)

# --- 2. CUSTOM CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #0f0f0f 0%, #1a1a2e 50%, #16213e 100%);
        border: 1px solid #00d4ff33;
        border-radius: 12px;
        padding: 2rem;
        margin-bottom: 1.5rem;
    }
    .main-title { font-size: 2.2rem; font-weight: 800; color: #00d4ff; margin: 0; }
    .main-subtitle { color: #888; font-size: 0.85rem; font-family: 'JetBrains Mono', monospace; margin-top: 0.3rem; }

    .metric-card { background: #111; border: 1px solid #222; border-radius: 10px; padding: 1.2rem 1.5rem; text-align: center; }
    .metric-value { font-size: 2.5rem; font-weight: 800; color: #fff; line-height: 1; font-family: 'JetBrains Mono', monospace; }
    .metric-label { font-size: 0.75rem; color: #666; text-transform: uppercase; letter-spacing: 1px; margin-top: 0.4rem; }
    .metric-card.pass .metric-value { color: #00ff88; }
    .metric-card.fail .metric-value { color: #ff4466; }
    .metric-card.rate .metric-value { color: #ffaa00; }

    .badge-defect { background: #ff446622; color: #ff4466; border: 1px solid #ff446644; padding: 3px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }
    .badge-pass { background: #00ff8822; color: #00ff88; border: 1px solid #00ff8844; padding: 3px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }
    .score-text { font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; color: #888; }
    .section-header { font-size: 1.1rem; font-weight: 700; color: #fff; border-left: 3px solid #00d4ff; padding-left: 0.75rem; margin: 1.5rem 0 1rem 0; }

    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# --- 3. HELPERS ---
@st.cache_resource
def load_backbone():
    model, _ = _build_backbone(backbone="resnet18")
    return model

@st.cache_resource
def load_knn_model(model_path):
    if os.path.exists(model_path):
        return AnomalyKNN.load(model_path)
    return None

def draw_defect_overlay(img_rgb, mask, alpha=0.45, overlay_color=(255, 50, 50),
                        box_color=(255, 60, 60), box_thickness=2, min_box_area=50):
    result = img_rgb.copy()
    if mask.any():
        color_layer = np.zeros_like(result, dtype=np.uint8)
        color_layer[mask > 0] = overlay_color
        mask_bool = mask > 0
        result[mask_bool] = (
            alpha * color_layer[mask_bool].astype(float) +
            (1 - alpha) * result[mask_bool].astype(float)
        ).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    defect_count = 0
    for label_id in range(1, num_labels):
        x, y, w, h, area = stats[label_id]
        if area < min_box_area:
            continue
        defect_count += 1
        cv2.rectangle(result, (x, y), (x + w, y + h), box_color, box_thickness)
        cv2.putText(result, f"#{defect_count}", (x + 2, max(y - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1, cv2.LINE_AA)
    return result, defect_count


# --- 4. HEADER ---
st.markdown("""
<div class="main-header">
    <div class="main-title">🔬 AI Visual QC Inspector</div>
    <div class="main-subtitle">ResNet18 + KNN · DAGM Class9 · Unsupervised Anomaly Detection · Accuracy 98%</div>
</div>
""", unsafe_allow_html=True)


# --- 5. SIDEBAR ---
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    model_path = st.text_input("Model Path", "out_class9/models/knn.joblib")

    st.markdown("### 🎯 Detection")
    threshold = st.slider("Anomaly Threshold", 0.10, 0.40, 0.1650, step=0.0001, format="%.4f")
    st.caption("Optimal: `0.1650` — F1: 92.20% | Acc: 98.00%")

    st.divider()
    st.markdown("### 🔬 DIP Settings")
    clahe_clip  = st.slider("CLAHE Clip Limit", 1.0, 5.0, 2.0)
    morph_open  = st.slider("Morph Open", 1, 9, 2, step=2)
    morph_close = st.slider("Morph Close", 1, 11, 3, step=2)
    min_area    = st.number_input("Min Defect Area (px²)", value=50)

    st.divider()
    st.markdown("### 🎨 Overlay")
    overlay_alpha = st.slider("Opacity", 0.1, 0.9, 0.45)
    min_box_area  = st.number_input("Min Box Area (px²)", value=50)

    st.divider()
    st.markdown("""
    <div style='font-size:0.75rem; color:#555; font-family: JetBrains Mono, monospace;'>
    🔴 DEFECT: score > threshold<br>
    🟢 PASS: score ≤ threshold
    </div>
    """, unsafe_allow_html=True)


# --- 6. MAIN ---
knn = load_knn_model(model_path)
backbone = load_backbone()

if knn is None:
    st.error(f"❌ ไม่พบโมเดลที่ `{model_path}`")
    st.stop()

uploaded_files = st.file_uploader(
    "📤 Upload Images",
    type=['png', 'jpg', 'jpeg'],
    accept_multiple_files=True,
    help="อัปโหลดรูปภาพหลายไฟล์พร้อมกัน"
)

if uploaded_files:
    metrics_placeholder = st.empty()
    st.markdown('<div class="section-header">📊 Inspection Results</div>', unsafe_allow_html=True)

    cols_per_row = 4
    rows = [st.columns(cols_per_row) for _ in range(
        (len(uploaded_files) + cols_per_row - 1) // cols_per_row
    )]

    results = []
    dip_cfg = {
        "resize_max": 768, "clahe_clip": clahe_clip, "bilateral_d": 5,
        "sharpen_amount": 0.7, "adaptive_block": 35, "adaptive_C": 5,
        "morph_open": int(morph_open), "morph_close": int(morph_close),
        "min_area_px": int(min_area),
    }

    for i, file in enumerate(uploaded_files):
        row_idx = i // cols_per_row
        col_idx = i % cols_per_row

        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, 1)

        feat = extract_feature(img_bgr, backbone)
        score = knn.score(feat)
        is_defect = score > threshold

        pre_img = preprocess(img_bgr, dip_cfg)
        mask = segment_defects(pre_img, dip_cfg)

        display_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        defect_count = 0
        if is_defect:
            display_img, defect_count = draw_defect_overlay(
                display_img, mask, alpha=overlay_alpha, min_box_area=int(min_box_area))

        results.append({
            "filename": file.name,
            "score": round(score, 4),
            "status": "DEFECT" if is_defect else "PASS",
            "dip_regions": defect_count,
            "threshold": threshold,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

        with rows[row_idx][col_idx]:
            st.image(display_img, use_container_width=True)
            label_html = '<span class="badge-defect">🚨 DEFECT</span>' if is_defect else '<span class="badge-pass">✅ PASS</span>'
            region_html = f"<div style='font-size:0.75rem; color:#666; margin-top:4px;'>🔴 {defect_count} region(s)</div>" if is_defect and defect_count > 0 else ""
            st.markdown(f"""
            <div style='padding: 0.5rem 0;'>
                <div style='font-weight:700; font-size:0.85rem; color:#ccc; margin-bottom:4px;'>{file.name}</div>
                <div class='score-text'>Score: <b style='color:{"#ff4466" if is_defect else "#00ff88"}'>{score:.4f}</b></div>
                <div style='margin-top:6px;'>{label_html}</div>
                {region_html}
            </div>
            """, unsafe_allow_html=True)

    # Metrics
    df = pd.DataFrame(results)
    n_total = len(df)
    n_pass = (df["status"] == "PASS").sum()
    n_defect = (df["status"] == "DEFECT").sum()
    defect_rate = n_defect / n_total * 100

    with metrics_placeholder.container():
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{n_total}</div><div class="metric-label">Total Items</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-card pass"><div class="metric-value">{n_pass}</div><div class="metric-label">✅ Passed</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-card fail"><div class="metric-value">{n_defect}</div><div class="metric-label">🚨 Defected</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="metric-card rate"><div class="metric-value">{defect_rate:.1f}%</div><div class="metric-label">Defect Rate</div></div>', unsafe_allow_html=True)

    # Export
    st.markdown('<div class="section-header">📥 Export Report</div>', unsafe_allow_html=True)
    col_csv, col_sum = st.columns(2)

    with col_csv:
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="⬇️ Download CSV Report",
            data=csv_buffer.getvalue(),
            file_name=f"qc_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col_sum:
        summary = f"""QC Inspection Summary
========================
Date       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Model      : {model_path}
Threshold  : {threshold:.4f}

Total Items: {n_total}
Passed     : {n_pass}
Defected   : {n_defect}
Defect Rate: {defect_rate:.1f}%
========================
Powered by ResNet18 + KNN
Accuracy: 98.00% | F1: 92.20%
"""
        st.download_button(
            label="⬇️ Download Summary TXT",
            data=summary,
            file_name=f"qc_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True
        )

    # Score Distribution Chart
    if len(df) > 1:
        st.markdown('<div class="section-header">📈 Score Distribution</div>', unsafe_allow_html=True)
        import altair as alt
        chart = alt.Chart(df).mark_bar(size=20).encode(
            x=alt.X("score:Q", bin=alt.Bin(maxbins=30), title="Anomaly Score"),
            y=alt.Y("count():Q", title="Count"),
            color=alt.Color("status:N", scale=alt.Scale(
                domain=["PASS", "DEFECT"], range=["#00ff88", "#ff4466"])),
            tooltip=["score:Q", "count():Q", "status:N"]
        ).properties(height=200).configure_view(strokeWidth=0).configure_axis(
            labelColor="#666", titleColor="#666", gridColor="#222"
        ).configure_legend(labelColor="#888", titleColor="#888")
        st.altair_chart(chart, use_container_width=True)

else:
    st.markdown("""
    <div style='text-align:center; padding: 4rem 2rem; color:#333; border: 1px dashed #222; border-radius:12px;'>
        <div style='font-size:3rem;'>📂</div>
        <div style='font-size:1.1rem; font-weight:700; color:#555; margin-top:1rem;'>Upload images to begin inspection</div>
        <div style='font-size:0.85rem; color:#444; margin-top:0.5rem;'>Supports PNG, JPG, JPEG · Multiple files at once</div>
    </div>
    """, unsafe_allow_html=True)