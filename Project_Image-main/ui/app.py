import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import streamlit as st
import numpy as np
import cv2
import torch
from PIL import Image
import os

# Import จากไฟล์โปรเจกต์ของคุณ
from qc.anomaly import AnomalyKNN, extract_feature, _build_backbone
from qc.dip import preprocess, segment_defects

# --- 1. CONFIGURATION & INITIALIZATION ---
st.set_page_config(layout="wide", page_title="AI Visual Inspection")

@st.cache_resource
def load_backbone():
    model, _ = _build_backbone(backbone="resnet18")
    return model

@st.cache_resource
def load_knn_model(model_path):
    if os.path.exists(model_path):
        return AnomalyKNN.load(model_path)
    return None


# ─────────────────────────────────────────────
# 🆕 HELPER: Semi-transparent overlay + bounding boxes
# ─────────────────────────────────────────────
def draw_defect_overlay(img_rgb: np.ndarray, mask: np.ndarray,
                         alpha: float = 0.45,
                         overlay_color: tuple = (255, 50, 50),
                         box_color: tuple = (255, 60, 60),
                         box_thickness: int = 2,
                         min_box_area: int = 50) -> np.ndarray:
    """
    วาด semi-transparent overlay สีแดงบนจุด defect
    และ bounding box รอบแต่ละ connected component

    Parameters
    ----------
    img_rgb       : รูปต้นฉบับ RGB (H, W, 3)  uint8
    mask          : binary mask จาก segment_defects (H, W) uint8
    alpha         : ความทึบของ overlay  0=ใส, 1=ทึบ (default 0.45)
    overlay_color : สี overlay RGB
    box_color     : สี bounding box RGB
    box_thickness : ความหนาเส้น bounding box
    min_box_area  : ขนาด box ขั้นต่ำ (px²) เพื่อกรอง noise
    """
    result = img_rgb.copy()

    # --- Semi-transparent fill ---
    if mask.any():
        color_layer = np.zeros_like(result, dtype=np.uint8)
        color_layer[mask > 0] = overlay_color
        # blend เฉพาะ pixel ที่มี mask
        mask_bool = mask > 0
        result[mask_bool] = (
            alpha * color_layer[mask_bool].astype(float) +
            (1 - alpha) * result[mask_bool].astype(float)
        ).astype(np.uint8)

    # --- Bounding boxes จาก connected components ---
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )

    defect_count = 0
    for label_id in range(1, num_labels):  # skip background (0)
        x, y, w, h, area = stats[label_id]
        if area < min_box_area:
            continue
        defect_count += 1
        # วาด bounding box
        cv2.rectangle(result, (x, y), (x + w, y + h), box_color, box_thickness)
        # label เล็กๆ บน box
        cv2.putText(
            result, f"#{defect_count}",
            (x + 2, max(y - 4, 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1, cv2.LINE_AA
        )

    return result, defect_count


# --- 2. UI HEADER ---
st.title("🔍 Industrial QC Inspection System")
st.markdown("ระบบตรวจจับความผิดปกติอัตโนมัติด้วย AI (ResNet18 + KNN) และ DIP Segmentation")

# --- 3. SIDEBAR SETTINGS ---
with st.sidebar:
    st.header("🛠 Configuration")
    model_path = st.text_input("Model Path", "out/models/knn.joblib")

    st.subheader("Decision Threshold")
    threshold = st.slider("Anomaly Threshold", 0.0, 1.0, 0.1600, format="%.4f")

    st.divider()
    st.subheader("🔬 DIP Settings (Segmentation)")
    clahe_clip = st.slider("CLAHE Clip Limit", 1.0, 5.0, 2.0)
    min_area = st.number_input("Min Defect Area (px)", value=100)

    st.divider()
    # 🆕 Overlay settings
    st.subheader("🎨 Overlay Settings")
    overlay_alpha = st.slider("Overlay Opacity", 0.1, 0.9, 0.45,
                               help="ความทึบของสีแดงที่ทับบน defect")
    min_box_area = st.number_input("Min Bounding Box Area (px²)", value=50,
                                    help="กรอง bounding box ที่เล็กเกินไป")

    st.divider()
    st.info("""
    **วิธีอ่านผล:**
    - :red[🚨 DEFECT]: Score > Threshold
    - :green[✅ PASS]: Score <= Threshold
    """)

# --- 4. MAIN LOGIC ---
knn = load_knn_model(model_path)
backbone = load_backbone()

if knn is None:
    st.error(f"❌ ไม่พบไฟล์โมเดลที่ {model_path} กรุณาตรวจสอบพาธไฟล์ .joblib อีกครั้ง")
else:
    uploaded_files = st.file_uploader(
        "📤 อัปโหลดรูปภาพ (เลือกได้หลายไฟล์พร้อมกัน)",
        type=['png', 'jpg', 'jpeg'],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.divider()

        # placeholder สำหรับ metrics (จะอัปเดตหลังวนลูปเสร็จ)
        metrics_placeholder = st.empty()

        st.subheader(f"📊 ผลการตรวจสอบ ({len(uploaded_files)} รายการ)")

        cols_per_row = 4
        rows = [st.columns(cols_per_row) for _ in range(
            (len(uploaded_files) + cols_per_row - 1) // cols_per_row
        )]

        results_list = []
        total_defect_regions = 0

        # วนลูปตรวจทุกรูป
        for i, file in enumerate(uploaded_files):
            row_idx = i // cols_per_row
            col_idx = i % cols_per_row

            # --- วิเคราะห์ ---
            file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, 1)

            # 1. AI Score
            feat = extract_feature(img_bgr, backbone)
            score = knn.score(feat)
            is_defect = score > threshold
            results_list.append(is_defect)

            # 2. DIP Segmentation
            dip_cfg = {"clahe_clip": clahe_clip, "min_area_px": int(min_area)}
            pre_img = preprocess(img_bgr, dip_cfg)
            mask = segment_defects(pre_img, dip_cfg)

            # 3. 🆕 สร้าง overlay ใหม่
            display_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            defect_count = 0
            if is_defect:
                display_img, defect_count = draw_defect_overlay(
                    display_img, mask,
                    alpha=overlay_alpha,
                    min_box_area=int(min_box_area)
                )
                total_defect_regions += defect_count

            # --- แสดงผลใน Grid ---
            with rows[row_idx][col_idx]:
                label = "🚨 DEFECT" if is_defect else "✅ PASS"
                color = "red" if is_defect else "green"

                st.image(display_img, use_container_width=True)
                st.markdown(f"**{file.name}**")
                st.markdown(f"Score: `{score:.4f}`")
                st.markdown(f":{color}[**{label}**]")
                # 🆕 แสดงจำนวน region ที่เจอ
                if is_defect and defect_count > 0:
                    st.caption(f"🔴 พบ {defect_count} จุด defect")
                elif is_defect:
                    st.caption("⚠️ AI ตรวจพบ แต่ DIP ไม่เจอ region")
                st.divider()

        # 🆕 อัปเดต metrics หลังวนลูปเสร็จ (แสดง 4 ค่า)
        with metrics_placeholder.container():
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("📦 Total Items", len(uploaded_files))
            with m2:
                st.metric("✅ Passed", results_list.count(False))
            with m3:
                st.metric("🚨 Defected", results_list.count(True))
            with m4:
                defect_rate = results_list.count(True) / len(results_list) * 100
                st.metric("📉 Defect Rate", f"{defect_rate:.1f}%")

    else:
        st.info("💡 เลือกรูปภาพหลายไฟล์จากโฟลเดอร์ Test เพื่อดูการทำงานแบบ Bulk Inspection")