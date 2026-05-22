"""
pdf_report.py
-------------
Generate a QC inspection PDF report for AI Visual QC Inspector.
Shows only DEFECT images with heatmap overlay.

Usage (from app.py):
    from pdf_report import generate_qc_pdf
    pdf_bytes = generate_qc_pdf(results, project_name="AI Visual QC Inspector")
"""

import io
import cv2
import numpy as np
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, HRFlowable, PageBreak
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

# ── Palette ────────────────────────────────────────────────────────────────
C_BLACK   = colors.HexColor("#111111")
C_RED     = colors.HexColor("#dc2626")
C_GREEN   = colors.HexColor("#16a34a")
C_AMBER   = colors.HexColor("#d97706")
C_GRAY    = colors.HexColor("#999999")
C_LIGHT   = colors.HexColor("#f5f5f5")
C_BORDER  = colors.HexColor("#e5e5e5")
C_REDBG   = colors.HexColor("#fef2f2")
C_GREENBG = colors.HexColor("#f0fdf4")

W, H = A4  # 595 x 842 pt

# ── Styles ──────────────────────────────────────────────────────────────────
def _styles():
    return {
        "title": ParagraphStyle(
            "title", fontName="Helvetica-Bold", fontSize=20,
            textColor=C_BLACK, spaceAfter=2
        ),
        "subtitle": ParagraphStyle(
            "subtitle", fontName="Helvetica", fontSize=8,
            textColor=C_GRAY, spaceAfter=0
        ),
        "section": ParagraphStyle(
            "section", fontName="Helvetica-Bold", fontSize=10,
            textColor=C_BLACK, spaceBefore=12, spaceAfter=6,
            borderPad=4, leftIndent=8,
            borderLeftColor=C_BLACK, borderLeftWidth=3
        ),
        "body": ParagraphStyle(
            "body", fontName="Helvetica", fontSize=8,
            textColor=C_BLACK, spaceAfter=2
        ),
        "mono": ParagraphStyle(
            "mono", fontName="Courier", fontSize=7,
            textColor=C_GRAY, spaceAfter=0
        ),
        "badge_defect": ParagraphStyle(
            "badge_defect", fontName="Helvetica-Bold", fontSize=7,
            textColor=C_RED, alignment=TA_CENTER
        ),
        "caption": ParagraphStyle(
            "caption", fontName="Helvetica", fontSize=7,
            textColor=C_GRAY, alignment=TA_CENTER, spaceAfter=0
        ),
    }


# ── numpy/cv2 image → ReportLab Image ───────────────────────────────────────
def _np_to_rl_image(img_rgb: np.ndarray, max_w_mm: float, max_h_mm: float) -> RLImage:
    """Convert numpy RGB image to ReportLab Image flowable."""
    success, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not success:
        raise ValueError("Failed to encode image")
    bio = io.BytesIO(buf.tobytes())

    max_w_pt = max_w_mm * mm
    max_h_pt = max_h_mm * mm
    h, w = img_rgb.shape[:2]
    scale = min(max_w_pt / w, max_h_pt / h)
    return RLImage(bio, width=w * scale, height=h * scale)


# ── Summary table ────────────────────────────────────────────────────────────
def _summary_table(n_total, n_pass, n_defect, defect_rate, material_class, threshold, s):
    rate_color = C_RED if defect_rate > 20 else C_AMBER if defect_rate > 5 else C_GREEN

    data = [
        ["Metric", "Value"],
        ["Material Class", material_class],
        ["Anomaly Threshold", f"{threshold:.4f}"],
        ["Total Inspected", str(n_total)],
        [Paragraph(f"<font color='#16a34a'><b>Passed</b></font>", s["body"]), str(n_pass)],
        [Paragraph(f"<font color='#dc2626'><b>Defected</b></font>", s["body"]), str(n_defect)],
        ["Defect Rate", f"{defect_rate:.1f}%"],
    ]

    col_w = [(W - 40 * mm) * 0.55, (W - 40 * mm) * 0.45]
    t = Table(data, colWidths=col_w)
    t.setStyle(TableStyle([
        # Header row
        ("BACKGROUND",   (0, 0), (-1, 0), C_BLACK),
        ("TEXTCOLOR",    (0, 0), (-1, 0), colors.white),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, 0), 9),
        ("ALIGN",        (0, 0), (-1, 0), "CENTER"),
        # Body rows
        ("FONTNAME",     (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",     (0, 1), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_LIGHT]),
        ("GRID",         (0, 0), (-1, -1), 0.5, C_BORDER),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
        # Defect rate color
        ("TEXTCOLOR",    (1, 6), (1, 6), rate_color),
        ("FONTNAME",     (1, 6), (1, 6), "Helvetica-Bold"),
    ]))
    return t


# ── Main generator ───────────────────────────────────────────────────────────
def generate_qc_pdf(
    results: list[dict],
    project_name: str = "AI Visual QC Inspector",
) -> bytes:
    """
    Generate PDF report.

    Parameters
    ----------
    results : list of dict, each containing:
        - filename   : str
        - score      : float
        - status     : "PASS" | "DEFECT"
        - dip_regions: int
        - threshold  : float
        - class      : str  (material class label)
        - timestamp  : str
        - display_img: np.ndarray (RGB, with heatmap already drawn)  ← optional
          If not present, original img_rgb is used (no overlay).
    project_name : str
        Shown in PDF header.

    Returns
    -------
    bytes  — raw PDF bytes, ready for st.download_button
    """

    s = _styles()
    buf = io.BytesIO()
    margin = 20 * mm

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin, rightMargin=margin,
        topMargin=margin, bottomMargin=margin,
        title=f"{project_name} — QC Report",
        author="AI Visual QC Inspector",
    )

    story = []

    # ── stats ──
    n_total   = len(results)
    n_defect  = sum(1 for r in results if r["status"] == "DEFECT")
    n_pass    = n_total - n_defect
    defect_rate = (n_defect / n_total * 100) if n_total else 0.0
    material_class = results[0]["class"] if results else "—"
    threshold      = results[0]["threshold"] if results else 0.5
    timestamp      = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    defect_results = [r for r in results if r["status"] == "DEFECT"]

    # ── HEADER ──────────────────────────────────────────────────────────────
    story.append(Paragraph(f"🔬 {project_name}", s["title"]))
    story.append(Paragraph(
        f"PatchCore · ResNet18 · DAGM 2007 · Generated: {timestamp}", s["subtitle"]
    ))
    story.append(HRFlowable(width="100%", thickness=0.5, color=C_BORDER, spaceAfter=12))

    # ── SUMMARY ─────────────────────────────────────────────────────────────
    story.append(Paragraph("📊 Inspection Summary", s["section"]))
    story.append(_summary_table(n_total, n_pass, n_defect, defect_rate,
                                material_class, threshold, s))
    story.append(Spacer(1, 10 * mm))

    # ── DEFECT IMAGES ────────────────────────────────────────────────────────
    if not defect_results:
        story.append(Paragraph("✅ No defects detected in this batch.", s["body"]))
    else:
        story.append(Paragraph(
            f"🚨 Defect Images ({len(defect_results)} item{'s' if len(defect_results) != 1 else ''})",
            s["section"]
        ))
        story.append(Spacer(1, 3 * mm))

        # 2-column grid
        COLS = 2
        img_max_w = (W - 2 * margin - 8 * mm) / COLS / mm  # mm
        img_max_h = 70  # mm

        for idx in range(0, len(defect_results), COLS):
            chunk = defect_results[idx: idx + COLS]
            cells = []
            for r in chunk:
                img_np = r.get("display_img")
                cell_parts = []

                if img_np is not None:
                    try:
                        rl_img = _np_to_rl_image(img_np, img_max_w, img_max_h)
                        cell_parts.append(rl_img)
                    except Exception:
                        cell_parts.append(Paragraph("[image unavailable]", s["caption"]))
                else:
                    cell_parts.append(Paragraph("[no image]", s["caption"]))

                cell_parts.append(Spacer(1, 2 * mm))
                cell_parts.append(Paragraph(
                    f"<b>{r['filename']}</b>", s["caption"]
                ))
                cell_parts.append(Paragraph(
                    f"Score: {r['score']:.4f}  |  Regions: {r['dip_regions']}", s["mono"]
                ))
                cells.append(cell_parts)

            # Pad to COLS if odd number
            while len(cells) < COLS:
                cells.append([Paragraph("", s["caption"])])

            col_w_pt = (W - 2 * margin - 8 * mm) / COLS
            tbl = Table([cells], colWidths=[col_w_pt] * COLS)
            tbl.setStyle(TableStyle([
                ("VALIGN",       (0, 0), (-1, -1), "TOP"),
                ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
                ("LEFTPADDING",  (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING",   (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING",(0, 0), (-1, -1), 6),
                ("BACKGROUND",   (0, 0), (-1, -1), C_REDBG),
                ("BOX",          (0, 0), (-1, -1), 0.5, C_BORDER),
                ("INNERGRID",    (0, 0), (-1, -1), 0.5, C_BORDER),
                ("ROUNDEDCORNERS", [4]),
            ]))
            story.append(tbl)
            story.append(Spacer(1, 4 * mm))

    # ── FOOTER LINE ──────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=C_BORDER, spaceBefore=8))
    story.append(Paragraph(
        f"Powered by PatchCore + ResNet18 · {project_name}",
        ParagraphStyle("footer", fontName="Helvetica", fontSize=7,
                       textColor=C_GRAY, alignment=TA_CENTER)
    ))

    doc.build(story)
    return buf.getvalue()
