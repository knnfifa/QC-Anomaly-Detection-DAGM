import sys
import os
import logging
import time
os.environ["TRUST_REMOTE_CODE"] = "1"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load

import streamlit as st
import numpy as np
import cv2
import pandas as pd
import io
import json
from datetime import datetime
from pathlib import Path
from anomalib.deploy import TorchInferencer
from pdf_report import generate_qc_pdf

# --- LOGGING SETUP ---
logging.basicConfig(
    filename="qc_app.log",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# --- INPUT VALIDATION ---
MAX_IMAGE_SIZE_MB = 10
MIN_IMAGE_DIM = 32
MAX_IMAGE_DIM = 4096
SUPPORTED_FORMATS = {'png', 'jpg', 'jpeg'}

def validate_image(file_bytes: np.ndarray, filename: str) -> tuple[bool, str]:
    """ตรวจสอบ image ก่อน inference"""
    # เช็คขนาดไฟล์
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_IMAGE_SIZE_MB:
        return False, f"File too large: {size_mb:.1f}MB (max {MAX_IMAGE_SIZE_MB}MB)"

    # เช็ค format
    ext = filename.rsplit('.', 1)[-1].lower()
    if ext not in SUPPORTED_FORMATS:
        return False, f"Unsupported format: .{ext}"

    # decode และเช็ค dimension
    img = cv2.imdecode(file_bytes, 1)
    if img is None:
        return False, "Cannot decode image — file may be corrupted"

    h, w = img.shape[:2]
    if h < MIN_IMAGE_DIM or w < MIN_IMAGE_DIM:
        return False, f"Image too small: {w}x{h}px (min {MIN_IMAGE_DIM}px)"
    if h > MAX_IMAGE_DIM or w > MAX_IMAGE_DIM:
        return False, f"Image too large: {w}x{h}px (max {MAX_IMAGE_DIM}px)"

    # เช็คว่าไม่ใช่รูปดำทั้งหมด
    if img.mean() < 1.0:
        return False, "Image appears to be completely black"

    return True, "OK"

# --- PAGE CONFIG ---
st.set_page_config(layout="wide", page_title="AI Visual QC Inspector", page_icon="🔬")

# --- CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

    .main-header {
        background: #fafafa;
        border: 0.5px solid #e5e5e5;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
    }
    .main-title { font-size: 1.8rem; font-weight: 800; color: #111; margin: 0; }
    .main-subtitle { color: #999; font-size: 0.82rem; font-family: 'JetBrains Mono', monospace; margin-top: 0.3rem; }

    .metric-card { background: #f5f5f5; border-radius: 8px; padding: 1rem 1.25rem; }
    .metric-value { font-size: 2rem; font-weight: 700; color: #111; line-height: 1; font-family: 'JetBrains Mono', monospace; }
    .metric-label { font-size: 0.72rem; color: #999; text-transform: uppercase; letter-spacing: 1px; margin-top: 0.3rem; }
    .metric-card.pass .metric-value { color: #16a34a; }
    .metric-card.fail .metric-value { color: #dc2626; }
    .metric-card.rate .metric-value { color: #d97706; }

    .badge-defect { background: #fef2f2; color: #dc2626; border: 0.5px solid #fecaca; padding: 2px 10px; border-radius: 20px; font-size: 0.72rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }
    .badge-pass { background: #f0fdf4; color: #16a34a; border: 0.5px solid #bbf7d0; padding: 2px 10px; border-radius: 20px; font-size: 0.72rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }
    .score-text { font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; color: #999; }
    .section-header { font-size: 1rem; font-weight: 700; color: #111; border-left: 3px solid #111; padding-left: 0.75rem; margin: 1.5rem 0 1rem 0; }

    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --- CLASS CONFIG ---
CLASS_CONFIG = {
    "Class 9 — Textile/Fabric (AUROC: 1.0 | F1: 100%)": {
        "model_path": "patchcore_output/export/weights/torch/model.pt",
        "threshold": 0.50,
        "description": "Textile surface · Optimal threshold: 0.4048 · F1: 100%"
    },
    "Class 4 — Metal Grid (AUROC: 1.0 | F1: 99.26%)": {
        "model_path": "patchcore_class4/export/weights/torch/patchcore_class4.pt",
        "threshold": 0.5192,
        "description": "Metal grid surface · Optimal threshold: 0.5192 · F1: 99.26%"
    },
    "Class 7 — Carbon Fiber (AUROC: 1.0 | F1: 97.30%)": {
        "model_path": "patchcore_class7/export/weights/torch/patchcore_class7.pt",
        "threshold": 0.5906,
        "description": "Carbon fiber surface · Optimal threshold: 0.5906 · F1: 97.30%"
    },
}

# --- HISTORY FILE ---
HISTORY_FILE = "qc_history.json"

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    return []

def save_history(session_data):
    history = load_history()
    history.append(session_data)
    with open(HISTORY_FILE, "w") as f:
        json.dump(history[-100:], f)  # เก็บแค่ 100 sessions ล่าสุด

# --- HELPERS ---
@st.cache_resource
def load_inferencer(model_path):
    if not os.path.exists(model_path):
        logger.error(f"Model not found: {model_path}")
        return None
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        inferencer = TorchInferencer(path=model_path, device=device)
        logger.info(f"Model loaded: {model_path} on {device}")
        return inferencer
    except Exception as e:
        logger.error(f"Failed to load model {model_path}: {e}")
        return None

def draw_anomaly_overlay(img_rgb, anomaly_map, threshold=0.5,
                         alpha=0.5, box_color=(220, 38, 38), min_box_area=50):
    result = img_rgb.copy()
    h, w = img_rgb.shape[:2]
    amap = anomaly_map.squeeze()
    if hasattr(amap, 'numpy'):
        amap = amap.cpu().numpy()
    amap = cv2.resize(amap, (w, h))
    amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
    mask = (amap_norm > threshold).astype(np.uint8) * 255
    heatmap = cv2.applyColorMap((amap_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    mask_bool = mask > 0
    if mask_bool.any():
        result[mask_bool] = (
            alpha * heatmap_rgb[mask_bool].astype(float) +
            (1 - alpha) * result[mask_bool].astype(float)
        ).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    defect_count = 0
    for label_id in range(1, num_labels):
        x, y, w_box, h_box, area = stats[label_id]
        if area < min_box_area:
            continue
        defect_count += 1
        cv2.rectangle(result, (x, y), (x + w_box, y + h_box), box_color, 2)
        cv2.putText(result, f"#{defect_count}", (x + 2, max(y - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, box_color, 1, cv2.LINE_AA)
    return result, defect_count


# --- HEADER ---
st.markdown("""
<div class="main-header">
    <div class="main-title">🔬 AI Visual QC Inspector</div>
    <div class="main-subtitle">PatchCore · ResNet18 · DAGM 2007 · Multi-Class Defect Detection</div>
</div>
""", unsafe_allow_html=True)


# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 🏭 Material Selection")
    selected_class = st.selectbox("Select Material Class", list(CLASS_CONFIG.keys()))
    cfg = CLASS_CONFIG[selected_class]
    st.caption(cfg["description"])

    st.divider()
    st.markdown("### 🎯 Detection")
    threshold = st.slider("Anomaly Threshold", 0.0, 1.0, cfg["threshold"], step=0.001, format="%.3f")

    st.divider()
    st.markdown("### 🎨 Overlay")
    overlay_alpha = st.slider("Heatmap Opacity", 0.1, 0.9, 0.50)
    heatmap_threshold = st.slider("Heatmap Threshold", 0.1, 0.9, 0.50, step=0.01)
    min_box_area = st.number_input("Min Box Area (px²)", value=50)

    st.divider()
    # History controls
    st.markdown("### 📋 History")
    if st.button("🗑️ Clear History", use_container_width=True):
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)
        st.success("History cleared!")

    st.divider()
    device = "GPU ✅" if torch.cuda.is_available() else "CPU"
    st.caption(f"Device: {device}")
    st.caption(f"Model: `{cfg['model_path']}`")


# --- TABS ---
tab_inspect, tab_history = st.tabs(["🔍 Inspection", "📈 History"])

# ══════════════════════════════════════════════════════════
# TAB 1: INSPECTION
# ══════════════════════════════════════════════════════════
with tab_inspect:
    inferencer = load_inferencer(cfg["model_path"])

    if inferencer is None:
        st.error(f"❌ ไม่พบโมเดลที่ `{cfg['model_path']}`")
        st.stop()

    uploaded_files = st.file_uploader(
        "📤 Upload Images",
        type=['png', 'jpg', 'jpeg'],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.get('upload_key', 0)}",
    )

    col_upload_btn, _ = st.columns([1, 4])
    with col_upload_btn:
        if st.button("🔄 Clear & New Batch", use_container_width=True):
            st.session_state["upload_key"] = st.session_state.get("upload_key", 0) + 1
            st.rerun()

    if uploaded_files:
        metrics_placeholder = st.empty()
        st.markdown('<div class="section-header">Inspection Results</div>', unsafe_allow_html=True)

        cols_per_row = 4
        rows = [st.columns(cols_per_row) for _ in range(
            (len(uploaded_files) + cols_per_row - 1) // cols_per_row
        )]

        results = []
        original_imgs = []  # เก็บรูปต้นฉบับสำหรับ side-by-side

        for i, file in enumerate(uploaded_files):
            row_idx = i // cols_per_row
            col_idx = i % cols_per_row

            file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)

            # ── Input Validation ──────────────────────────────────────────
            is_valid, error_msg = validate_image(file_bytes, file.name)
            if not is_valid:
                logger.warning(f"Invalid image {file.name}: {error_msg}")
                with rows[row_idx][col_idx]:
                    st.image(np.zeros((100, 100, 3), dtype=np.uint8), use_container_width=True)
                    st.markdown(f"""
                    <div style='padding:0.4rem 0;'>
                        <div style='font-weight:700; font-size:0.82rem; color:#333; margin-bottom:4px;'>{file.name}</div>
                        <div style='font-size:0.75rem; color:#dc2626;'>⚠️ {error_msg}</div>
                    </div>
                    """, unsafe_allow_html=True)
                continue

            img_bgr = cv2.imdecode(file_bytes, 1)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # ── Inference with timing ─────────────────────────────────────
            try:
                t_start = time.perf_counter()
                result = inferencer.predict(img_bgr)
                inference_ms = (time.perf_counter() - t_start) * 1000
                score = float(result.pred_score)
                logger.info(f"Inference {file.name}: score={score:.4f} time={inference_ms:.1f}ms")
            except Exception as e:
                logger.error(f"Inference failed for {file.name}: {e}")
                with rows[row_idx][col_idx]:
                    st.markdown(f"""
                    <div style='padding:0.4rem 0;'>
                        <div style='font-weight:700; font-size:0.82rem; color:#333;'>{file.name}</div>
                        <div style='font-size:0.75rem; color:#dc2626;'>❌ Inference failed</div>
                    </div>
                    """, unsafe_allow_html=True)
                continue

            # Confidence + Uncertainty
            margin = 0.05
            if score > threshold + margin:
                status = "DEFECT"
                confidence = "High"
            elif score > threshold - margin:
                status = "UNCERTAIN"
                confidence = "Low"
            else:
                status = "PASS"
                confidence = "High"

            is_defect = status in ["DEFECT", "UNCERTAIN"]

            display_img = img_rgb.copy()
            defect_count = 0
            if is_defect and result.anomaly_map is not None:
                display_img, defect_count = draw_anomaly_overlay(
                    display_img, result.anomaly_map,
                    threshold=heatmap_threshold,
                    alpha=overlay_alpha,
                    min_box_area=int(min_box_area)
                )

            results.append({
                "filename": file.name,
                "score": round(score, 4),
                "status": status,
                "confidence": confidence,
                "dip_regions": defect_count,
                "threshold": threshold,
                "class": selected_class,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "display_img": display_img,
                "original_img": img_rgb,
            })

            with rows[row_idx][col_idx]:
                st.image(display_img, use_container_width=True)
                if status == "DEFECT":
                    label_html = '<span class="badge-defect">🚨 DEFECT</span>'
                elif status == "UNCERTAIN":
                    label_html = '<span style="background:#fffbeb; color:#d97706; border:0.5px solid #fde68a; padding:2px 10px; border-radius:20px; font-size:0.72rem; font-weight:700; font-family:JetBrains Mono,monospace;">⚠️ UNCERTAIN</span>'
                else:
                    label_html = '<span class="badge-pass">✅ PASS</span>'

                conf_html = f"<div style='font-size:0.70rem; color:#aaa; margin-top:2px;'>Confidence: {'🔴 Low' if confidence=='Low' else '🟢 High'}</div>"
                region_html = f"<div style='font-size:0.72rem; color:#999; margin-top:4px;'>🔴 {defect_count} region(s)</div>" if is_defect and defect_count > 0 else ""

                score_color = "#dc2626" if status == "DEFECT" else "#d97706" if status == "UNCERTAIN" else "#16a34a"
                st.markdown(f"""
                <div style='padding: 0.4rem 0;'>
                    <div style='font-weight:700; font-size:0.82rem; color:#333; margin-bottom:4px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;'>{file.name}</div>
                    <div class='score-text'>Score: <b style='color:{score_color}'>{score:.4f}</b></div>
                    <div style='margin-top:5px;'>{label_html}</div>
                    {conf_html}
                    {region_html}
                    <div style='font-size:0.68rem; color:#ccc; margin-top:2px;'>⏱ {inference_ms:.0f}ms</div>
                </div>
                """, unsafe_allow_html=True)

        # Metrics
        df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("display_img", "original_img")} for r in results])
        n_total = len(df)
        n_pass = (df["status"] == "PASS").sum()
        n_defect = (df["status"] == "DEFECT").sum()
        n_uncertain = (df["status"] == "UNCERTAIN").sum()
        defect_rate = (n_defect + n_uncertain) / n_total * 100

        with metrics_placeholder.container():
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.markdown(f'<div class="metric-card"><div class="metric-value">{n_total}</div><div class="metric-label">Total</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card pass"><div class="metric-value">{n_pass}</div><div class="metric-label">Passed</div></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-card fail"><div class="metric-value">{n_defect}</div><div class="metric-label">Defected</div></div>', unsafe_allow_html=True)
            with c4:
                st.markdown(f'<div class="metric-card" style="background:#fffbeb;"><div class="metric-value" style="color:#d97706;">{n_uncertain}</div><div class="metric-label">Uncertain</div></div>', unsafe_allow_html=True)
            with c5:
                st.markdown(f'<div class="metric-card rate"><div class="metric-value">{defect_rate:.1f}%</div><div class="metric-label">Defect Rate</div></div>', unsafe_allow_html=True)

        # ── Side-by-side comparison ─────────────────────────────────────────
        st.markdown('<div class="section-header">🔍 Side-by-Side Comparison</div>', unsafe_allow_html=True)
        
        defect_results = [r for r in results if r["status"] in ["DEFECT", "UNCERTAIN"]]
        if defect_results:
            filenames = [r["filename"] for r in defect_results]
            selected_file = st.selectbox("Select image to compare", filenames)
            selected_result = next(r for r in defect_results if r["filename"] == selected_file)

            col_orig, col_heat = st.columns(2)
            with col_orig:
                st.markdown("**Original Image**")
                st.image(selected_result["original_img"], use_container_width=True)
            with col_heat:
                st.markdown(f"**Heatmap — Score: `{selected_result['score']:.4f}` · {selected_result['status']}**")
                st.image(selected_result["display_img"], use_container_width=True)
        else:
            st.info("No defect images to compare — all images passed ✅")

        # ── Export ──────────────────────────────────────────────────────────
        st.markdown('<div class="section-header">Export Report</div>', unsafe_allow_html=True)
        col_pdf, col_csv, col_sum = st.columns(3)

        with col_pdf:
            if st.button("⚙️ Generate PDF Report", use_container_width=True):
                with st.spinner("Generating PDF…"):
                    try:
                        pdf_bytes = generate_qc_pdf(results, project_name="AI Visual QC Inspector")
                        st.download_button(
                            label="⬇️ Download PDF",
                            data=pdf_bytes,
                            file_name=f"qc_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                        )
                    except Exception as e:
                        st.error(f"PDF generation failed: {e}")

        with col_csv:
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="⬇️ Download CSV",
                data=csv_buffer.getvalue(),
                file_name=f"qc_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col_sum:
            summary = f"""QC Inspection Summary
========================
Date       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Class      : {selected_class}
Threshold  : {threshold:.3f}

Total Items: {n_total}
Passed     : {n_pass}
Defected   : {n_defect}
Uncertain  : {n_uncertain}
Defect Rate: {defect_rate:.1f}%
========================
Powered by PatchCore + ResNet18
"""
            st.download_button(
                label="⬇️ Download Summary",
                data=summary,
                file_name=f"qc_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )

        # Score Distribution Chart
        if len(df) > 1:
            st.markdown('<div class="section-header">Score Distribution</div>', unsafe_allow_html=True)
            import altair as alt
            chart = alt.Chart(df).mark_bar().encode(
                x=alt.X("score:Q", bin=alt.Bin(maxbins=30), title="Anomaly Score"),
                y=alt.Y("count():Q", title="Count"),
                color=alt.Color("status:N", scale=alt.Scale(
                    domain=["PASS", "UNCERTAIN", "DEFECT"],
                    range=["#16a34a", "#d97706", "#dc2626"])),
                tooltip=["score:Q", "count():Q", "status:N"]
            ).properties(height=180).configure_view(strokeWidth=0).configure_axis(
                labelColor="#999", titleColor="#999", gridColor="#f0f0f0"
            ).configure_legend(labelColor="#666", titleColor="#666")
            st.altair_chart(chart, use_container_width=True)

        # Model Performance
        st.markdown('<div class="section-header">📊 Model Performance</div>', unsafe_allow_html=True)
        perf_data = {
            "Class 9 — Textile/Fabric":  {"F1": "100.00%", "AUROC": "1.000", "Threshold": "0.4048", "Precision": "100%", "Recall": "100%"},
            "Class 4 — Metal Grid":      {"F1": "99.26%",  "AUROC": "1.000", "Threshold": "0.5192", "Precision": "98.55%", "Recall": "100%"},
            "Class 7 — Carbon Fiber":    {"F1": "97.30%",  "AUROC": "1.000", "Threshold": "0.5906", "Precision": "96.67%", "Recall": "98%"},
        }
        col_p1, col_p2, col_p3 = st.columns(3)
        for col, (cls_name, metrics) in zip([col_p1, col_p2, col_p3], perf_data.items()):
            short_name = cls_name.split("—")[1].strip()
            with col:
                st.markdown(f"""
                <div style='background:#f9f9f9; border:0.5px solid #eee; border-radius:8px; padding:1rem;'>
                    <div style='font-weight:700; font-size:0.85rem; color:#333; margin-bottom:8px;'>{short_name}</div>
                    <div style='display:grid; grid-template-columns:1fr 1fr; gap:6px;'>
                        <div style='font-size:0.75rem; color:#999;'>F1 Score</div>
                        <div style='font-size:0.75rem; font-weight:700; color:#16a34a; text-align:right;'>{metrics['F1']}</div>
                        <div style='font-size:0.75rem; color:#999;'>AUROC</div>
                        <div style='font-size:0.75rem; font-weight:700; color:#16a34a; text-align:right;'>{metrics['AUROC']}</div>
                        <div style='font-size:0.75rem; color:#999;'>Precision</div>
                        <div style='font-size:0.75rem; font-weight:700; color:#333; text-align:right;'>{metrics['Precision']}</div>
                        <div style='font-size:0.75rem; color:#999;'>Recall</div>
                        <div style='font-size:0.75rem; font-weight:700; color:#333; text-align:right;'>{metrics['Recall']}</div>
                        <div style='font-size:0.75rem; color:#999;'>Threshold</div>
                        <div style='font-size:0.75rem; font-family:monospace; color:#666; text-align:right;'>{metrics['Threshold']}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # ── Save to History ─────────────────────────────────────────────────
        save_history({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "class": selected_class,
            "total": int(n_total),
            "passed": int(n_pass),
            "defected": int(n_defect),
            "uncertain": int(n_uncertain),
            "defect_rate": round(float(defect_rate), 2),
        })

    else:
        st.markdown("""
        <div style='text-align:center; padding: 4rem 2rem; border: 0.5px dashed #ddd; border-radius:12px;'>
            <div style='font-size:2.5rem;'>📂</div>
            <div style='font-size:1rem; font-weight:700; color:#666; margin-top:1rem;'>Upload images to begin inspection</div>
            <div style='font-size:0.82rem; color:#aaa; margin-top:0.5rem;'>PNG · JPG · JPEG · Multiple files supported</div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# TAB 2: HISTORY
# ══════════════════════════════════════════════════════════
with tab_history:
    st.markdown('<div class="section-header">📈 Inspection History</div>', unsafe_allow_html=True)

    history = load_history()

    if not history:
        st.info("ยังไม่มี history ครับ ลอง inspect รูปก่อนแล้วกลับมาดูที่นี่")
    else:
        hist_df = pd.DataFrame(history)

        # Summary metrics
        h1, h2, h3, h4 = st.columns(4)
        with h1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{len(hist_df)}</div><div class="metric-label">Total Sessions</div></div>', unsafe_allow_html=True)
        with h2:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{int(hist_df["total"].sum())}</div><div class="metric-label">Total Inspected</div></div>', unsafe_allow_html=True)
        with h3:
            st.markdown(f'<div class="metric-card fail"><div class="metric-value">{int(hist_df["defected"].sum())}</div><div class="metric-label">Total Defected</div></div>', unsafe_allow_html=True)
        with h4:
            avg_rate = hist_df["defect_rate"].mean()
            st.markdown(f'<div class="metric-card rate"><div class="metric-value">{avg_rate:.1f}%</div><div class="metric-label">Avg Defect Rate</div></div>', unsafe_allow_html=True)

        # Defect rate trend chart
        st.markdown('<div class="section-header">Defect Rate Trend</div>', unsafe_allow_html=True)
        import altair as alt
        hist_df["session"] = range(1, len(hist_df) + 1)
        trend_chart = alt.Chart(hist_df).mark_line(point=True, color="#dc2626").encode(
            x=alt.X("session:O", title="Session #"),
            y=alt.Y("defect_rate:Q", title="Defect Rate (%)", scale=alt.Scale(domain=[0, 100])),
            tooltip=["timestamp:N", "class:N", "total:Q", "defected:Q", "defect_rate:Q"]
        ).properties(height=200).configure_view(strokeWidth=0).configure_axis(
            labelColor="#999", titleColor="#999", gridColor="#f0f0f0"
        )
        st.altair_chart(trend_chart, use_container_width=True)

        # Defect count per class
        st.markdown('<div class="section-header">Defects by Class</div>', unsafe_allow_html=True)
        class_summary = hist_df.groupby("class").agg(
            total=("total", "sum"),
            defected=("defected", "sum")
        ).reset_index()
        class_summary["defect_rate"] = (class_summary["defected"] / class_summary["total"] * 100).round(2)
        
        bar_chart = alt.Chart(class_summary).mark_bar().encode(
            x=alt.X("class:N", title="Material Class", axis=alt.Axis(labelAngle=-20)),
            y=alt.Y("defect_rate:Q", title="Defect Rate (%)"),
            color=alt.value("#dc2626"),
            tooltip=["class:N", "total:Q", "defected:Q", "defect_rate:Q"]
        ).properties(height=200).configure_view(strokeWidth=0).configure_axis(
            labelColor="#999", titleColor="#999", gridColor="#f0f0f0"
        )
        st.altair_chart(bar_chart, use_container_width=True)

        # History table
        st.markdown('<div class="section-header">Session Log</div>', unsafe_allow_html=True)
        st.dataframe(
            hist_df[["timestamp", "class", "total", "passed", "defected", "uncertain", "defect_rate"]].sort_values("timestamp", ascending=False),
            use_container_width=True,
            hide_index=True
        )

        # Export history
        csv_hist = io.StringIO()
        hist_df.to_csv(csv_hist, index=False)
        st.download_button(
            label="⬇️ Export History CSV",
            data=csv_hist.getvalue(),
            file_name=f"qc_history_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )