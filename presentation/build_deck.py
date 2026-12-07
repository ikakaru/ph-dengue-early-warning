"""Build the final project deck from checked-in artifacts.

Run from the repository root:
    python3 presentation/build_deck.py

The deck is generated from scratch with python-pptx: blank layouts, explicit
geometry, native charts and the two dashboard screenshots. No template and no
network assets.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_MARK
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation"
ASSETS = OUT / "assets"
DECK = OUT / "Final Presentation.pptx"

# --------------------------------------------------------------------------
# Design system
# --------------------------------------------------------------------------
INK = RGBColor(0x14, 0x28, 0x2B)
INK_SOFT = RGBColor(0x3D, 0x55, 0x58)
MUTED = RGBColor(0x65, 0x7A, 0x7C)
TEAL = RGBColor(0x0E, 0x5C, 0x55)
TEAL_DEEP = RGBColor(0x09, 0x3F, 0x3B)
TEAL_MID = RGBColor(0x2F, 0x77, 0x6F)
TEAL_LIGHT = RGBColor(0xDD, 0xEC, 0xE8)
TEAL_PALE = RGBColor(0xF0, 0xF6, 0xF4)
PAPER = RGBColor(0xFB, 0xFC, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE = RGBColor(0xD6, 0xE2, 0xDE)
GRAY = RGBColor(0x8A, 0x9A, 0x9B)
GRAY_FILL = RGBColor(0xEC, 0xF0, 0xEE)

BODY = "Arial"
DISPLAY = "Georgia"
MONO = "Menlo"

SW, SH = 13.333, 7.5
L, R = 0.72, SW - 0.72
CW = R - L


def rgb_hex(color: RGBColor) -> str:
    return str(color)


def set_spacing(run, hundredths: int) -> None:
    run._r.get_or_add_rPr().set("spc", str(hundredths))


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    size: float = 24,
    color: RGBColor = INK,
    font: str = BODY,
    bold: bool = False,
    italic: bool = False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    spacing: float = 1.0,
    space_after: float = 0,
    margins: float = 0,
    caps: bool = False,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(margins)
    tf.margin_right = Inches(margins)
    tf.margin_top = Inches(margins)
    tf.margin_bottom = Inches(margins)

    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(space_after)
        p.space_before = Pt(0)
        run = p.add_run()
        run.text = line.upper() if caps else line
        f = run.font
        f.name = font
        f.size = Pt(size)
        f.bold = bold
        f.italic = italic
        f.color.rgb = color
        if caps:
            set_spacing(run, 120)
    return box


def add_rich(
    slide,
    parts,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    size: float = 24,
    font: str = BODY,
    color: RGBColor = INK,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    spacing: float = 1.05,
    margins: float = 0,
):
    """One paragraph made of (text, overrides) runs."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(margins)
    tf.margin_right = Inches(margins)
    tf.margin_top = Inches(margins)
    tf.margin_bottom = Inches(margins)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = spacing
    for text, over in parts:
        run = p.add_run()
        run.text = text
        f = run.font
        f.name = over.get("font", font)
        f.size = Pt(over.get("size", size))
        f.bold = over.get("bold", False)
        f.italic = over.get("italic", False)
        f.color.rgb = over.get("color", color)
    return box


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: RGBColor | None = None,
    line: RGBColor | None = None,
    line_width: float = 0.75,
    shape=MSO_SHAPE.RECTANGLE,
    radius: float | None = None,
):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.shadow.inherit = False
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_width)
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    return shp


def add_line(slide, x1, y1, x2, y2, *, color=LINE, width=0.75):
    ln = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    ln.line.color.rgb = color
    ln.line.width = Pt(width)
    return ln




def add_bullet_list(slide, items, x, y, w, h, *, size=19, gap_pt=5, color=INK):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.02
        p.space_before = Pt(0)
        p.space_after = Pt(gap_pt)
        bullet = p.add_run()
        bullet.text = "\u2022  "
        bullet.font.name = BODY
        bullet.font.size = Pt(size)
        bullet.font.bold = True
        bullet.font.color.rgb = TEAL
        run = p.add_run()
        run.text = item
        run.font.name = BODY
        run.font.size = Pt(size)
        run.font.color.rgb = color
    return box

def add_bullet(slide, text, x, y, w, *, size=22, gap=0.62, color=INK, dot_color=TEAL):
    add_rect(slide, x, y + 0.115, 0.07, 0.07, fill=dot_color)
    add_text(slide, text, x + 0.24, y, w - 0.24, gap, size=size, color=color, spacing=1.02)


def add_header(slide, num: str, kicker: str, title: str, subtitle: str | None = None):
    add_rect(slide, L, 0.56, 0.14, 0.14, fill=TEAL)
    add_text(
        slide, kicker, L + 0.28, 0.46, 7.6, 0.3, size=10.5, color=TEAL,
        bold=True, caps=True,
    )
    add_text(slide, f"{prs.slides.index(slide) + 1:02d} / 12", R - 0.9, 0.47, 0.9, 0.25, size=10, color=MUTED,
             align=PP_ALIGN.RIGHT)
    add_text(slide, title, L, 0.78, CW, 0.78, size=33, font=DISPLAY, bold=True,
             color=INK, spacing=0.98)
    if subtitle:
        add_text(slide, subtitle, L, 1.50, CW, 0.34, size=16.5, color=INK_SOFT)
        add_line(slide, L, 1.98, R, 1.98, color=LINE, width=1)
        return 2.16
    add_line(slide, L, 1.72, R, 1.72, color=LINE, width=1)
    return 1.92


def add_footer(slide, num: int, label: str = "Dengue early warning · Philippines"):
    add_line(slide, L, 7.04, R, 7.04, color=LINE, width=0.75)
    add_text(slide, label, L, 7.10, 9.0, 0.22, size=9.5, color=MUTED)
    add_text(slide, f"{num:02d}", R - 0.5, 7.10, 0.5, 0.22, size=9.5, color=MUTED,
             align=PP_ALIGN.RIGHT)


def add_source(slide, text: str, y: float = 6.70):
    add_text(slide, text, L, y, CW, 0.24, size=9.5, color=MUTED, italic=True)


def add_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


def add_table(
    slide,
    data,
    x,
    y,
    w,
    h,
    *,
    col_widths,
    row_heights,
    font_size=14,
    header_size=12,
    header=True,
    highlight_row=None,
    aligns=None,
    header_aligns=None,
):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    table.first_row = False
    table.horz_banding = False
    table.vert_banding = False
    for i, cw in enumerate(col_widths):
        table.columns[i].width = Inches(cw)
    for i, rh in enumerate(row_heights):
        table.rows[i].height = Inches(rh)

    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.09)
            cell.margin_right = Inches(0.09)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            is_head = header and r == 0
            is_high = highlight_row is not None and r == highlight_row
            if is_head:
                cell.fill.solid()
                cell.fill.fore_color.rgb = TEAL_DEEP
            elif is_high:
                cell.fill.solid()
                cell.fill.fore_color.rgb = TEAL_LIGHT
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if r % 2 else TEAL_PALE
            cell.text = str(data[r][c])
            for p in cell.text_frame.paragraphs:
                p.space_before = Pt(0)
                p.space_after = Pt(0)
                p.line_spacing = 1.0
                if aligns and not is_head and c in aligns:
                    p.alignment = aligns[c]
                elif header_aligns and is_head and c in header_aligns:
                    p.alignment = header_aligns[c]
                else:
                    p.alignment = PP_ALIGN.LEFT
                for run in p.runs:
                    run.font.name = BODY
                    run.font.size = Pt(header_size if is_head else font_size)
                    run.font.bold = is_head or is_high
                    run.font.color.rgb = WHITE if is_head else (TEAL_DEEP if is_high else INK)
    return table


def add_picture(slide, path, x, y, w, h):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    add_rect(slide, x, y, w, h, fill=None, line=LINE, line_width=0.9)
    return pic


def add_metric(slide, x, y, w, value, label, *, value_size=40, label_size=12):
    add_text(slide, value, x, y, w, 0.62, size=value_size, font=DISPLAY, bold=True,
             color=TEAL_DEEP, spacing=0.95)
    add_text(slide, label, x, y + 0.62, w, 0.32, size=label_size, color=MUTED,
             caps=True)


# --------------------------------------------------------------------------
# Load facts
# --------------------------------------------------------------------------
metrics = json.loads((ROOT / "models/metrics.json").read_text())
models = metrics["models"]
lr, rf, gb, naive = (
    models["linear_regression"],
    models["random_forest"],
    models["gradient_boosting"],
    models["naive_last_week"],
)
forecasts = pd.read_csv(ROOT / "models/forecasts.csv")
central = forecasts[forecasts["region_name"] == "Central Luzon (III)"].sort_values("horizon")
central_total = central["forecast_cases"].sum()
national_h1 = forecasts[forecasts["horizon"] == 1]["forecast_cases"].sum()

per_region = pd.read_csv(ROOT / "reports/tables/per_region_rmse.csv")
lr_wins = int((per_region["best_model"] == "linear_regression").sum())

# Coverage grid source
weekly = pd.read_csv(ROOT / "data/processed/regional_weekly.csv")
years = list(range(2016, 2026))
region_order = [
    "REGION I", "REGION II", "REGION III", "REGION IV-A", "NCR", "CAR", "MIMAROPA",
    "REGION V", "REGION VI", "REGION VII", "REGION VIII", "REGION IX", "REGION X",
    "REGION XI", "REGION XII", "REGION XIII", "BARMM",
]
coverage = (
    weekly.assign(n=1)
    .pivot_table(index="region", columns="year", values="n", aggfunc="sum")
    .reindex(region_order)
    .reindex(columns=years)
    .fillna(0)
)

# --------------------------------------------------------------------------
# Presentation
# --------------------------------------------------------------------------
prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
blank = prs.slide_layouts[6]


def new_slide(bg=PAPER):
    s = prs.slides.add_slide(blank)
    fill = s.background.fill
    fill.solid()
    fill.fore_color.rgb = bg
    return s


# ==========================================================================
# 1. TITLE
# ==========================================================================
s = new_slide(WHITE)
add_rect(s, 0, 0, 0.16, SH, fill=TEAL_DEEP)
add_text(s, "Final project  ·  Machine learning  ·  2026", 0.9, 0.78, 7.4, 0.3,
         size=11, color=TEAL, bold=True, caps=True)
add_text(s, "Philippine Dengue\nEarly Warning System", 0.9, 1.18, 7.3, 1.95,
         size=46, font=DISPLAY, bold=True, color=INK, spacing=0.94)
add_text(s, "Using machine learning to estimate dengue cases one to four weeks ahead",
         0.9, 3.28, 6.9, 0.95, size=22, color=INK_SOFT, spacing=1.12)
add_line(s, 0.9, 4.46, 6.1, 4.46, color=LINE, width=1)
add_text(s, "[Student Name]", 0.9, 4.66, 4.5, 0.34, size=19, bold=True, color=INK)
add_text(s, "Course code · Section", 0.9, 5.02, 4.8, 0.28, size=14, color=INK_SOFT)
add_text(s, "1 December 2026", 0.9, 5.32, 4.0, 0.28, size=14, color=MUTED)

# Right fact panel
add_rect(s, 8.25, 1.18, 4.25, 4.72, fill=TEAL_PALE)
add_rect(s, 8.25, 1.18, 0.06, 4.72, fill=TEAL)
add_text(s, "At a glance", 8.58, 1.46, 3.4, 0.28, size=11, color=TEAL, bold=True, caps=True)
add_metric(s, 8.58, 1.85, 3.5, "1 week", "forecast lead time", value_size=34)
add_line(s, 8.58, 2.78, 11.95, 2.78, color=LINE, width=0.75)
add_metric(s, 8.58, 2.95, 3.5, "17", "regions covered", value_size=40)
add_line(s, 8.58, 3.78, 11.95, 3.78, color=LINE, width=0.75)
add_metric(s, 8.58, 3.95, 3.5, "6,664", "weekly records used", value_size=40)
add_text(s, "2016–2019  ·  2022–2025", 8.58, 5.02, 3.5, 0.28, size=11, color=MUTED)
add_text(s, "Dengue reports + rainfall + weather", 8.58, 5.30, 3.5, 0.5,
         size=10.5, color=MUTED, spacing=1.05)

# 17 region marks
for i in range(17):
    tint = TEAL if i % 3 == 0 else (TEAL_MID if i % 3 == 1 else RGBColor(0x7F, 0xAB, 0xA4))
    add_rect(s, 0.9 + i * 0.385, 6.36, 0.26, 0.09, fill=tint)
add_text(s, "Planning aid, not medical advice.", 0.9, 6.62, 6.0, 0.26, size=10, color=MUTED)
add_footer(s, 1)
add_notes(s, "Open with the decision, not the algorithm: a regional health office has to choose where to put vector-control effort, clinic capacity and community messaging this week. The project asks whether a simple, reproducible model can give that office a defensible one-week signal. The answer is a measured yes on absolute error, with explicit limits.")

# ==========================================================================
# 2. PROBLEM
# ==========================================================================
s = new_slide()
top = add_header(s, "01", "The problem", "Dengue gives a short, uneven warning.")
add_text(s, "Dengue is endemic in the Philippines. Cases rise with the wet season, "
           "vary sharply by region, and can turn within a few weeks.",
         L, top, 6.25, 1.55, size=22, color=INK, spacing=1.08)
add_bullet_list(s, [
    "The burden lands on local health systems: clinics, laboratories and vector control.",
    "The decisions are weekly and regional: where to spray, where to staff, whom to inform.",
    "One week of lead time is operationally useful. Four weeks is a planning horizon.",
], L, 3.45, 6.15, 2.05, size=19, gap_pt=5)
add_text(s, "Who decides", L, 5.71, 1.5, 0.28, size=10.5, color=TEAL, bold=True, caps=True)
add_text(s, "LGU and regional health-office dengue coordinators, surveillance officers "
           "and health-education teams preparing a weekly briefing.",
         L, 5.98, 6.15, 0.60, size=14, color=INK_SOFT, spacing=1.08)

# Right timeline
panel_x = 7.55
add_rect(s, panel_x, top + 0.05, 5.05, 4.55, fill=WHITE, line=LINE, line_width=0.9)
add_text(s, "The decision window", panel_x + 0.34, top + 0.30, 4.3, 0.28,
         size=10.5, color=TEAL, bold=True, caps=True)

steps = [
    ("Week t", "Surveillance report lands", "Cases are already reported; the rise is visible."),
    ("Week t + 1", "Outcome to predict", "The model's one-week target."),
    ("Weeks t + 2–4", "Planning horizon", "Recursive outlook for capacity and vector control."),
]
for i, (when, what, detail) in enumerate(steps):
    y = top + 0.78 + i * 1.18
    add_rect(s, panel_x + 0.34, y + 0.08, 0.22, 0.22, fill=TEAL if i < 2 else WHITE,
             line=TEAL, line_width=1.2)
    if i < 2:
        add_line(s, panel_x + 0.45, y + 0.30, panel_x + 0.45, y + 1.0, color=TEAL_LIGHT, width=2)
    add_text(s, when, panel_x + 0.78, y, 1.65, 0.26, size=12, color=TEAL, bold=True)
    add_text(s, what, panel_x + 2.35, y - 0.01, 2.35, 0.28, size=13.5, bold=True)
    add_text(s, detail, panel_x + 2.35, y + 0.28, 2.35, 0.62, size=11, color=INK_SOFT,
             spacing=1.05)
add_rect(s, panel_x + 0.34, top + 4.05, 4.38, 0.30, fill=TEAL_LIGHT)
add_text(s, "The gap: action must start before the next report.", panel_x + 0.48,
         top + 4.10, 4.1, 0.22, size=10.5, color=TEAL_DEEP, bold=True)

add_source(s, "Source: DOH surveillance via Zenodo 10.5281/zenodo.21978184; project brief and product definition.")
add_footer(s, 2)
add_notes(s, "Dengue's burden is local and seasonal, and the people who act on it work on a weekly rhythm. The model is not trying to replace surveillance or clinical judgement; it is trying to move one useful number one week earlier. Frame the problem as a decision window, not as a forecasting puzzle.")

# ==========================================================================
# 3. OBJECTIVES
# ==========================================================================
s = new_slide()
top = add_header(s, "02", "Objective and scope", "Five goals for a practical early-warning tool.")
objectives = [
    ("01", "Combine weekly dengue reports and weather information for all 17 Philippine regions."),
    ("02", "Use only information that would have been available at the time of each forecast."),
    ("03", "Compare three machine-learning models with a simple “same as last week” forecast."),
    ("04", "Check how well the system identifies possible increases in dengue cases."),
    ("05", "Create a dashboard with four-week forecasts and easy-to-read risk levels."),
]
for i, (n, text) in enumerate(objectives):
    y = top + 0.10 + i * 0.78
    add_text(s, n, L, y + 0.02, 0.55, 0.3, size=12, font=DISPLAY, color=TEAL, bold=True)
    add_text(s, text, L + 0.62, y, 7.45, 0.66, size=20, color=INK, spacing=1.06)
    add_line(s, L + 0.62, y + 0.70, L + 7.95, y + 0.70, color=LINE, width=0.6)

# Scope panel
px = 9.15
add_rect(s, px, top + 0.02, 3.45, 3.92, fill=TEAL_DEEP)
add_text(s, "In scope", px + 0.32, top + 0.30, 2.8, 0.26, size=10, color=RGBColor(0xBF, 0xDC, 0xD6),
         bold=True, caps=True)
add_text(s, "17 regions · weekly · 1–4 weeks\nRetrospective evaluation\nPlanning signal, not diagnosis",
         px + 0.32, top + 0.62, 2.85, 1.18, size=13.5, color=WHITE, spacing=1.22)
add_line(s, px + 0.32, top + 1.95, px + 3.10, top + 1.95, color=RGBColor(0x3A, 0x6D, 0x67), width=0.75)
add_text(s, "Out of scope", px + 0.32, top + 2.12, 2.8, 0.26, size=10, color=RGBColor(0xBF, 0xDC, 0xD6),
         bold=True, caps=True)
add_text(s, "Barangay or city scale\nClinical advice\nReal-time feeds · causal weather claims",
         px + 0.32, top + 2.44, 2.95, 1.15, size=12.5, color=WHITE, spacing=1.20)

add_source(s, "Scope follows the proposal and the build contract in contracts.md.")
add_footer(s, 3)
add_notes(s, "These five objectives map one-to-one onto the pipeline: data, features and protocol, model comparison, early-warning evaluation, and the app. The scope fence matters: the unit is the region-week, the output is a planning signal, and nothing here is clinical advice. Say what is out of scope before someone asks.")

# ==========================================================================
# 4. DATA
# ==========================================================================
s = new_slide()
top = add_header(s, "03", "Data", "Eight years of weekly information across 17 regions.")
add_text(s, "7,072", L, top, 1.6, 0.55, size=34, font=DISPLAY, bold=True, color=TEAL_DEEP)
add_text(s, "raw region-weeks", L, top + 0.55, 1.9, 0.24, size=10, color=MUTED, caps=True)
add_text(s, "6,664", L + 2.05, top, 1.6, 0.55, size=34, font=DISPLAY, bold=True, color=TEAL_DEEP)
add_text(s, "rows used for the model", L + 2.05, top + 0.55, 1.9, 0.24, size=10, color=MUTED, caps=True)
add_text(s, "60", L + 4.10, top, 1.0, 0.55, size=34, font=DISPLAY, bold=True, color=TEAL_DEEP)
add_text(s, "information items", L + 4.10, top + 0.55, 1.4, 0.24, size=10, color=MUTED, caps=True)

data_rows = [
    ("Source", "Zenodo 10.5281/zenodo.21978184 · “Regional Data”"),
    ("Surveillance", "DOH weekly cases (DC_DOH), 17 administrative regions"),
    ("Weather", "CHIRPS/HDX rainfall · ERA5-Land temperature and humidity"),
    ("Coverage", "2016–2019 and 2022–2025 · 416 observed ISO weeks"),
    ("Gap", "2020–2021 excluded by the publisher · 104 weeks"),
    ("Prediction", "next week’s dengue cases in the same region"),
]
add_table(
    s, [("Field", "Value"), *data_rows], L, 2.92, 7.55, 3.15,
    col_widths=[1.42, 6.13],
    row_heights=[0.34, 0.52, 0.52, 0.52, 0.52, 0.44, 0.44],
    font_size=12.5, header_size=10.5,
)

# Coverage grid
gx, gy = 8.72, 2.88
cell_w, cell_h = 0.315, 0.145
add_text(s, "Coverage by region and year", gx, gy - 0.28, 3.8, 0.24, size=9.5,
         color=TEAL, bold=True, caps=True)
for j, year in enumerate(years):
    add_text(s, str(year)[2:], gx + 0.72 + j * cell_w, gy - 0.02, cell_w, 0.18,
             size=7.5, color=MUTED, align=PP_ALIGN.CENTER)
for i, region in enumerate(region_order):
    yy = gy + 0.22 + i * cell_h
    add_text(s, region.replace("REGION ", "R"), gx, yy - 0.02, 0.68, 0.16, size=7.2,
             color=INK_SOFT)
    for j, year in enumerate(years):
        val = coverage.loc[region, year] if region in coverage.index else 0
        add_rect(s, gx + 0.72 + j * cell_w, yy, cell_w - 0.035, cell_h - 0.035,
                 fill=TEAL if val > 0 else GRAY_FILL)
add_text(s, "teal = observed week   ·   grey = no data", gx, gy + 2.86, 3.7, 0.22,
         size=8.5, color=MUTED)
add_text(s, "Rows drop the first 12 weeks of each segment (no rolling history) "
           "and the final week (no next-week target).",
         gx, gy + 3.14, 3.75, 0.62, size=9.5, color=INK_SOFT, spacing=1.08)

add_source(s, "Source: Pelitro et al. (2026), Zenodo 10.5281/zenodo.21978184; data/processed/regional_weekly.csv and features.csv.")
add_footer(s, 4)
add_notes(s, "The publisher's panel is the backbone: 7,072 region-weeks across 17 regions, with 2020–2021 removed because of the COVID surveillance disruption. The modelling frame is smaller because each row needs twelve weeks of history and a next-week target. Point at the coverage grid: the gap is structural, not random missingness.")

# ==========================================================================
# 5. PREPARATION
# ==========================================================================
s = new_slide()
top = add_header(s, "04", "How I trained and tested the model", "A fair process: learn from the past, then test on new data.")
# Timeline
ty = top + 0.04
seg1_w, gap_w, seg2_w = 4.55, 2.45, 4.45
add_rect(s, L, ty, seg1_w, 0.46, fill=TEAL)
add_rect(s, L + seg1_w, ty, gap_w, 0.46, fill=GRAY_FILL, line=LINE)
add_rect(s, L + seg1_w + gap_w, ty, seg2_w, 0.46, fill=TEAL)
add_text(s, "2016–2019", L + 0.18, ty + 0.12, 2.0, 0.24, size=11, color=WHITE, bold=True)
add_text(s, "104 weeks excluded", L + seg1_w + 0.18, ty + 0.12, 2.1, 0.24, size=10.5,
         color=MUTED, bold=True)
add_text(s, "2022–2025", L + seg1_w + gap_w + 0.18, ty + 0.12, 1.8, 0.24, size=11,
         color=WHITE, bold=True)
add_text(s, "Segment 1", L, ty + 0.54, 2.2, 0.2, size=9.5, color=MUTED, caps=True)
add_text(s, "gap", L + seg1_w + 0.18, ty + 0.54, 1.4, 0.2, size=9.5, color=MUTED, caps=True)
add_text(s, "Segment 2", L + seg1_w + gap_w, ty + 0.54, 2.2, 0.2, size=9.5, color=MUTED, caps=True)
add_text(s, "Past-data calculations restart after the data gap.", L, ty + 0.82,
         CW, 0.26, size=11, color=TEAL_DEEP, italic=True)

# Feature families
fy = ty + 1.20
add_text(s, "Step 1 · Prepare the information", L, fy, 4.6, 0.26, size=10.5, color=TEAL,
         bold=True, caps=True)
features = [
    ("Past cases", "recent dengue reports, averages, changes, and highest recent value"),
    ("Weather", "recent rainfall, temperature, and humidity"),
    ("Time of year", "seasonal patterns based on the week of the year"),
    ("Region", "the selected Philippine region"),
]
for i, (name, detail) in enumerate(features):
    yy = fy + 0.38 + i * 0.60
    add_text(s, name, L, yy, 1.02, 0.24, size=11.5, color=TEAL_DEEP, bold=True)
    add_text(s, detail, L + 1.05, yy, 4.35, 0.56, size=10.5, color=INK_SOFT, spacing=1.05)
add_rect(s, L, fy + 2.78, 5.35, 0.34, fill=TEAL_LIGHT)
add_text(s, "The same preparation is used for training and for the dashboard forecast.",
         L + 0.14, fy + 2.84, 5.05, 0.22, size=9.2, color=TEAL_DEEP, bold=True)

# Split protocol
px = 6.55
add_text(s, "Steps 2–5 · Train, choose, and test", px, fy, 5.9, 0.26, size=10.5, color=TEAL,
         bold=True, caps=True)
protocol = [
    ("Learn from earlier data", "2016–2022"),
    ("Check 2023", "884 weekly records · choose model"),
    ("Make the choice", "do not use final test data"),
    ("Learn again", "all data before 2024 · 4,913 records"),
    ("Final check", "2024–25 · 1,751 records"),
]
for i, (head, detail) in enumerate(protocol):
    yy = fy + 0.38 + i * 0.56
    add_rect(s, px, yy, 0.24, 0.24, fill=TEAL if i in (4,) else WHITE,
             line=TEAL, line_width=1.1)
    if i < 4:
        add_line(s, px + 0.12, yy + 0.24, px + 0.12, yy + 0.56, color=TEAL_LIGHT, width=2)
    add_text(s, head, px + 0.42, yy - 0.03, 2.35, 0.24, size=11.5, color=INK, bold=True)
    add_text(s, detail, px + 2.55, yy - 0.02, 3.15, 0.24, size=10.2, color=INK_SOFT)
add_text(s, "This is a fair test because the 2024–25 answers were not used when choosing the final model.",
         px, fy + 3.05, 5.95, 0.42, size=9.2, color=INK_SOFT, spacing=1.08)

add_source(s, "Source: README §Methodology; models/model_card.md; src/features.py and src/train.py.")
add_footer(s, 5)
add_notes(s, "Every feature is computed only from information available at the forecast origin, and the segment logic prevents any lag from crossing the 2020–2021 gap. The 2023 validation window sits inside the pre-2024 training period, but the selection fit stops before 2023; the final model is then refit on all pre-2024 data. This is the answer to the leakage question, so walk the diagram slowly.")

# ==========================================================================
# 6. MODELS
# ==========================================================================
s = new_slide()
top = add_header(s, "05", "Models", "Three ML models compared with a simple forecast.")
cards = [
    ("Linear Regression", "Selected model", "Looks for clear patterns between past dengue reports, weather, and the next week’s cases.", True),
    ("Random Forest", "400 decision trees", "Combines many decision trees to find more complex patterns in the data.", False),
    ("Gradient Boosting", "400 small improvements", "Builds a forecast step by step, improving earlier mistakes.", False),
    ("Last-week forecast", "simple comparison", "Assumes next week will be similar to the latest reported week.", False),
]
card_w = 2.83
card_gap = 0.20
for i, (name, spec, detail, selected) in enumerate(cards):
    x = L + i * (card_w + card_gap)
    add_rect(s, x, top, card_w, 2.72, fill=TEAL_PALE if selected else WHITE,
             line=TEAL if selected else LINE, line_width=1.2 if selected else 0.9)
    add_text(s, name, x + 0.22, top + 0.22, card_w - 0.44, 0.52, size=15, bold=True,
             color=TEAL_DEEP if selected else INK, spacing=0.98)
    add_text(s, spec, x + 0.22, top + 0.80, card_w - 0.44, 0.24, size=9.5, color=TEAL if selected else MUTED,
             bold=True, caps=True)
    add_text(s, detail, x + 0.22, top + 1.14, card_w - 0.42, 1.35, size=10.5,
             color=INK_SOFT, spacing=1.12)
    if selected:
        add_rect(s, x + 0.22, top + 2.45, 0.95, 0.22, fill=TEAL)
        add_text(s, "SELECTED", x + 0.30, top + 2.48, 0.85, 0.18, size=7.2,
                 color=WHITE, bold=True, caps=True)

# Selection band
by = top + 3.02
add_rect(s, L, by, CW, 1.32, fill=WHITE, line=LINE, line_width=0.9)
add_text(s, "How we chose", L + 0.24, by + 0.18, 1.55, 0.22, size=9.5, color=TEAL,
         bold=True, caps=True)
add_text(s, "We selected the model with the smallest average case-count error in 2023.",
         L + 1.78, by + 0.14, 6.9, 0.30, size=12, bold=True, color=INK)
add_text(s, "Validation RMSE", L + 1.78, by + 0.58, 1.4, 0.22, size=9, color=MUTED, caps=True)
vals = [("Linear", "44.26", TEAL_DEEP), ("Forest", "51.89", INK_SOFT),
        ("Boost", "55.74", INK_SOFT)]
for i, (name, val, col) in enumerate(vals):
    add_text(s, name, L + 3.30 + i * 1.55, by + 0.52, 0.75, 0.22, size=9, color=MUTED)
    add_text(s, val, L + 3.95 + i * 1.55, by + 0.46, 0.85, 0.34, size=14, font=DISPLAY,
             bold=True, color=col)
add_text(s, "Test scored once", 10.75, by + 0.18, 1.6, 0.22, size=9, color=TEAL,
         bold=True, caps=True)
add_text(s, "2024–25", 10.75, by + 0.46, 1.4, 0.28, size=12, color=INK, bold=True)
add_text(s, "No tuning on test", 10.75, by + 0.80, 1.5, 0.22, size=9, color=INK_SOFT)

add_text(s, "Other versions were also tested, but predicting the actual number of cases worked best.",
         L, by + 1.48, CW, 0.24, size=9.5, color=MUTED, italic=True)
add_source(s, "Source: models/model_card.md; models/metrics.json validation block.")
add_footer(s, 6)
add_notes(s, "We deliberately kept the model set small and pre-registered the selection rule: lowest 2023 validation RMSE, never the test window. Persistence is in the comparison to prevent self-congratulation. The trees are reasonable tabular learners, but they cannot extrapolate above the largest count they saw in training, which matters in a record epidemic year.")

# ==========================================================================
# 7. RESULTS
# ==========================================================================
s = new_slide()
top = add_header(s, "06", "Results", "Linear Regression had the lowest case-count error.")

rows = [
    ("Model", "Average\nerror", "Larger-error\nmeasure", "Overall\nfit", "% error"),
    ("Linear Regression", f"{lr['mae']:.3f}", f"{lr['rmse']:.3f}", f"{lr['r2']:.3f}", f"{lr['smape']:.2f}"),
    ("Random Forest", f"{rf['mae']:.3f}", f"{rf['rmse']:.3f}", f"{rf['r2']:.3f}", f"{rf['smape']:.2f}"),
    ("Gradient Boosting", f"{gb['mae']:.3f}", f"{gb['rmse']:.3f}", f"{gb['r2']:.3f}", f"{gb['smape']:.2f}"),
    ("Persistence", f"{naive['mae']:.3f}", f"{naive['rmse']:.3f}", f"{naive['r2']:.3f}", f"{naive['smape']:.2f}"),
]
add_table(
    s, rows, L, top + 0.02, 6.15, 2.58,
    col_widths=[2.08, 0.95, 1.0, 0.82, 1.05],
    row_heights=[0.44, 0.54, 0.54, 0.54, 0.52],
    font_size=13, header_size=10.5, highlight_row=1,
    aligns={1: PP_ALIGN.RIGHT, 2: PP_ALIGN.RIGHT, 3: PP_ALIGN.RIGHT, 4: PP_ALIGN.RIGHT},
    header_aligns={1: PP_ALIGN.RIGHT, 2: PP_ALIGN.RIGHT, 3: PP_ALIGN.RIGHT, 4: PP_ALIGN.RIGHT},
)
add_text(s, "Fair final test: 1,751 new weekly records · 2024-01-01 to 2025-12-15", L, top + 2.72, 5.9, 0.24,
         size=9.5, color=MUTED)
add_text(s, "Linear Regression had a 19.15% average percentage difference from actual cases on this unseen test data.",
         L, top + 2.98, 5.9, 0.42, size=9.5, color=INK_SOFT, italic=True, spacing=1.05)

# Native chart
cd = CategoryChartData()
cd.categories = ["Linear", "Random forest", "Gradient boost", "Persistence"]
cd.add_series("Test RMSE", (lr["rmse"], rf["rmse"], gb["rmse"], naive["rmse"]))
gframe = s.shapes.add_chart(
    XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(7.05), Inches(top - 0.02), Inches(5.5), Inches(3.85), cd
)
chart = gframe.chart
chart.font.name = BODY
chart.font.size = Pt(10)
chart.font.color.rgb = INK_SOFT
chart.has_legend = False
chart.has_title = True
chart.chart_title.text_frame.text = "Case-count error · lower is better"
for p in chart.chart_title.text_frame.paragraphs:
    p.font.name = BODY
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = INK

plot = chart.plots[0]
plot.gap_width = 58
plot.overlap = 0
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format = "0.0"
dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.name = BODY
dl.font.size = Pt(10.5)
dl.font.bold = True
dl.font.color.rgb = INK

series = chart.series[0]
for i, point in enumerate(series.points):
    point.format.fill.solid()
    point.format.fill.fore_color.rgb = TEAL if i == 0 else (GRAY if i == 3 else RGBColor(0xB9, 0xC9, 0xC5))
    point.format.line.fill.background()

va = chart.value_axis
va.minimum_scale = 0
va.maximum_scale = 160
va.major_unit = 40
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = LINE
va.major_gridlines.format.line.width = Pt(0.5)
va.format.line.fill.background()
va.tick_labels.font.size = Pt(9.5)
va.tick_labels.font.color.rgb = MUTED
va.has_title = True
va.axis_title.text_frame.text = "Case-count error"
for p in va.axis_title.text_frame.paragraphs:
    p.font.name = BODY
    p.font.size = Pt(9.5)
    p.font.color.rgb = MUTED

ca = chart.category_axis
ca.format.line.color.rgb = LINE
ca.tick_labels.font.size = Pt(9.5)
ca.tick_labels.font.color.rgb = INK_SOFT
ca.major_tick_mark = XL_TICK_MARK.NONE

# Takeaway band
by = top + 3.92
add_rect(s, L, by, CW, 0.72, fill=TEAL_LIGHT)
add_rich(
    s,
    [
        ("8.87% lower case-count error", {"bold": True, "color": TEAL_DEEP, "size": 17}),
        (" and ", {"size": 15, "color": INK}),
        ("9.6% lower average error", {"bold": True, "color": TEAL_DEEP, "size": 17}),
        (" than the simple last-week forecast. The simple forecast was better at percentage error.",
         {"size": 15, "color": INK}),
    ],
    L + 0.22, by + 0.20, CW - 0.44, 0.38, size=15,
)
add_source(s, "Source: models/metrics.json · test window 2024-01-01 to 2025-12-15 · n = 1,751 per model.")
add_footer(s, 7)
add_notes(s, "Lead with the honest headline: the selected model wins on absolute case error, not on relative error. The chart is a native PowerPoint chart, so the numbers can be inspected and edited. The 8.87% RMSE gain is modest; say that before anyone else does.")

# ==========================================================================
# 8. WHAT THE ERRORS MEAN
# ==========================================================================
s = new_slide()
top = add_header(s, "07", "What the results mean", "Better at predicting case counts than percentages.")

cols = [
    ("Case-count error", "8.87%", "lower than the simple last-week forecast",
     "Its average error was also 9.6% lower. This matters most when planning for the number of cases."),
    ("Percentage error", "19.15%", "compared with 16.56% for the simple forecast",
     "The simple forecast did better here because weeks with very few cases can distort percentages."),
    ("Regional results", "13 / 17", "regions where Linear Regression performed better",
     "Results vary by region. This is why the dashboard presents a forecast as support, not a guarantee."),
]
for i, (kicker, big, sub, detail) in enumerate(cols):
    x = L + i * 3.98
    add_text(s, kicker, x, top, 3.55, 0.24, size=9.5, color=TEAL, bold=True, caps=True)
    add_text(s, big, x, top + 0.32, 3.62, 0.65, size=38, font=DISPLAY, bold=True,
             color=TEAL_DEEP, spacing=0.95)
    add_text(s, sub, x, top + 1.00, 3.52, 0.26, size=10.5, color=INK, bold=True)
    add_text(s, detail, x, top + 1.30, 3.55, 1.15, size=11, color=INK_SOFT, spacing=1.10)
    if i < 2:
        add_line(s, x + 3.78, top + 0.05, x + 3.78, top + 2.35, color=LINE, width=0.75)

add_line(s, L, top + 2.58, R, top + 2.58, color=LINE, width=1)
add_text(s, "Why one overall score can look too positive", L, top + 2.78, 5.4, 0.26, size=10.5,
         color=TEAL, bold=True, caps=True)
limits = [
    ("The overall score combines all regions.", "It rewards getting regional levels right, not week-to-week timing."),
    ("Worst misses are turning points.", "Sharp rises and falls in NCR, III, IV-A and CAR, not average weeks."),
    ("One test window, one draw.", "2023 was quiet; 2024–25 was not. This is not a guaranteed accuracy."),
]
for i, (head, detail) in enumerate(limits):
    x = L + i * 4.0
    add_text(s, head, x, top + 3.12, 3.65, 0.26, size=12, bold=True, color=INK)
    add_text(s, detail, x, top + 3.42, 3.62, 0.82, size=10.5, color=INK_SOFT, spacing=1.08)
    if i < 2:
        add_line(s, x + 3.80, top + 3.10, x + 3.80, top + 4.20, color=LINE, width=0.75)

add_rect(s, L, top + 4.18, CW, 0.46, fill=WHITE, line=LINE, line_width=0.8)
add_text(s, "The honest claim is modest, measured skill — not outbreak foresight.",
         L + 0.22, top + 4.27, CW - 0.44, 0.26, size=13.5, font=DISPLAY, italic=True,
         color=TEAL_DEEP)
add_source(s, "Source: models/metrics.json; reports/evaluation.md §1–2; reports/tables/per_region_rmse.csv.")
add_footer(s, 8)
add_notes(s, "If someone challenges the 0.961 R², agree: it is pooled and inflated by between-region differences in case levels. The within-region view and the per-region table are more honest. The model's bad weeks are epidemic turning points, which is exactly where a one-week-lag model is weakest. This slide is the defence against overclaiming.")

# ==========================================================================
# 9. EARLY-WARNING LAYER
# ==========================================================================
s = new_slide()
top = add_header(s, "08", "Early-warning forecast", "A four-week outlook with a realistic expected range.")
add_text(s, "How the forecast works", L, top, 5.8, 0.24, size=9.5, color=TEAL, bold=True, caps=True)
bullets = [
    ("Four weeks ahead", "the forecast for one week helps estimate the next week, up to week four."),
    ("Weather assumption", "rainfall, temperature, and humidity stay at their latest reported values."),
    ("Expected range", "a likely lower-to-upper range based on how past forecasts performed."),
    ("Risk level", "based on whether predicted cases are higher than recent and usual seasonal levels."),
]
for i, (head, detail) in enumerate(bullets):
    y = top + 0.32 + i * 0.53
    add_rect(s, L, y + 0.10, 0.07, 0.07, fill=TEAL)
    add_rich(
        s,
        [(head + " — ", {"bold": True, "color": INK, "size": 11.5}),
         (detail, {"color": INK_SOFT, "size": 11})],
        L + 0.22, y, 6.25, 0.48, size=11,
    )

# Example table
ey = top + 2.52
add_text(s, "Worked example · Central Luzon (III)", L, ey, 5.9, 0.24, size=9.5,
         color=TEAL, bold=True, caps=True)
ex_rows = [("Horizon", "Forecast", "80% range", "Tier")]
for _, row in central.iterrows():
    ex_rows.append((
        f"W{int(row['horizon'])}",
        f"{row['forecast_cases']:.0f}",
        f"{row['lower']:.0f}–{row['upper']:.0f}",
        str(row["risk_level"]),
    ))
add_table(
    s, ex_rows, L, ey + 0.28, 5.95, 1.65,
    col_widths=[0.95, 1.25, 1.75, 2.0],
    row_heights=[0.33, 0.33, 0.33, 0.33, 0.33],
    font_size=11, header_size=9,
    aligns={0: PP_ALIGN.LEFT, 1: PP_ALIGN.RIGHT, 2: PP_ALIGN.RIGHT, 3: PP_ALIGN.LEFT},
    header_aligns={1: PP_ALIGN.RIGHT, 2: PP_ALIGN.RIGHT},
)
add_text(s, f"Four-week total {central_total:,.0f} cases · all four tiers Low. "
           "This is a planning path, not a promise.",
         L, ey + 1.98, 5.95, 0.38, size=9.5, color=INK_SOFT, italic=True, spacing=1.05)

# Alert panel
px = 7.55
add_rect(s, px, top, 5.05, 4.55, fill=WHITE, line=LINE, line_width=0.9)
add_text(s, "Early-warning check", px + 0.30, top + 0.24, 4.4, 0.26, size=9.5,
         color=TEAL, bold=True, caps=True)
add_rich(
    s,
    [("119", {"bold": True, "size": 26, "font": DISPLAY, "color": TEAL_DEEP}),
     (" surge events · ", {"size": 11, "color": INK}),
     ("6.8%", {"bold": True, "size": 12, "color": TEAL_DEEP}),
     (" base rate · ", {"size": 11, "color": INK}),
     ("8.3×", {"bold": True, "size": 12, "color": TEAL_DEEP}),
     (" lift", {"size": 11, "color": INK})],
    px + 0.30, top + 0.58, 4.45, 0.48, size=11,
)
alert_rows = [
    ("Forecast", "Correct\nalerts", "Found\nincreases", "Balance"),
    ("Linear Regression", "56.2%", "68.9%", "0.619"),
    ("Persistence", "89.7%", "21.8%", "0.351"),
]
add_table(
    s, alert_rows, px + 0.30, top + 1.26, 4.45, 1.55,
    col_widths=[1.75, 0.95, 0.85, 0.90],
    row_heights=[0.40, 0.46, 0.46],
    font_size=10.5, header_size=8.5, highlight_row=1,
    aligns={1: PP_ALIGN.RIGHT, 2: PP_ALIGN.RIGHT, 3: PP_ALIGN.RIGHT},
    header_aligns={1: PP_ALIGN.RIGHT, 2: PP_ALIGN.RIGHT, 3: PP_ALIGN.RIGHT},
)
add_text(s, "The system found 82 real increases, but it also gave 64 false alerts and missed 37.",
         px + 0.30, top + 2.96, 4.45, 0.48, size=9.5, color=INK_SOFT, spacing=1.05)
add_text(s, "Very large increases are still difficult to predict. The system should support, not replace, health decisions.",
         px + 0.30, top + 3.48, 4.45, 0.48, size=9.5, color=INK_SOFT, spacing=1.05)
add_text(s, "Risk levels: Low · Moderate · High · Very High",
         px + 0.30, top + 4.10, 4.45, 0.24, size=8.8, color=MUTED, bold=True)

add_source(s, "Source: models/forecasts.csv; reports/evaluation.md §3 and §5; models/interval_quantiles.json.")
add_footer(s, 9)
add_notes(s, "The interval is an empirical planning range, not a calibrated probability guarantee: it comes from residuals of a 2022–23 rolling-origin backtest, pooled across regions. Weather is held at its last observed value for weeks 2–4, so multi-week uncertainty is understated. The alert backtest is the operational question: at 1.5×, the model finds 68.9% of surges but 64 of its 146 alerts are false.")

# ==========================================================================
# 10. APPLICATION
# ==========================================================================
s = new_slide()
top = add_header(s, "09", "Application", "From data to an easy weekly briefing.")

# Three current captures from docs/. Crops remove the sidebar and share one
# 1130 x 898 (1.258) frame so the triptych has equal geometry.
img_w, img_h = 3.82, 3.04
xs = [L, L + 4.01, L + 8.02]
add_picture(s, ASSETS / "docs-overview.png", xs[0], top, img_w, img_h)
add_picture(s, ASSETS / "docs-national.png", xs[1], top, img_w, img_h)
add_picture(s, ASSETS / "docs-run.png", xs[2], top, img_w, img_h)
captions = [
    "Region briefing · history + four-week outlook",
    "National view · regions sorted by tier",
    "Try a scenario · change the latest values",
]
for x, caption in zip(xs, captions):
    add_text(s, caption, x, top + 3.10, img_w, 0.22, size=8.6, color=INK_SOFT)

# Flow
fy = top + 3.38
add_text(s, "Try a scenario", L, fy, 5.8, 0.22, size=8.8, color=TEAL,
         bold=True, caps=True)
flow = [
    ("Choose", "region + latest\nweekly information"),
    ("Prepare", "turn the information\ninto model inputs"),
    ("Predict", "use the saved\ntrained model"),
    ("Show", "cases + expected\nrange + risk level"),
]
bw, gap = 2.72, 0.32
for i, (head, detail) in enumerate(flow):
    x = L + i * (bw + gap)
    add_rect(s, x, fy + 0.20, bw, 0.60, fill=TEAL_PALE, line=LINE, line_width=0.8)
    add_text(s, head, x + 0.16, fy + 0.25, 0.9, 0.22, size=8.8, color=TEAL, bold=True, caps=True)
    add_text(s, detail, x + 1.05, fy + 0.24, bw - 1.15, 0.50, size=9.2, color=INK, spacing=1.05)
    if i < 3:
        arrow = s.shapes.add_shape(
            MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.06), Inches(fy + 0.42), Inches(0.20), Inches(0.16)
        )
        arrow.shadow.inherit = False
        arrow.fill.solid()
        arrow.fill.fore_color.rgb = TEAL
        arrow.line.fill.background()

add_text(s, "The app uses the trained model to make a new four-week forecast. With the same values, it matches "
            "the saved forecast; changing the values lets users explore a what-if scenario.",
         L, fy + 0.86, CW, 0.34, size=9.2, color=INK_SOFT, spacing=1.05)

add_source(s, "Screenshots: docs/app-overview.png, docs/app-national.png, docs/app-run-model.png (1440 px).", y=6.76)
add_footer(s, 10)
add_notes(s, "The visual direction is a regional incident log, not a generic dashboard: manila and ivory ground, ink-black rules, bottle-green accent, a stamped risk badge, and a flat table-like KPI strip. The three captures are the region briefing, the national risk table, and the Run model tab. Live inference is real: input, feature rebuild, model, then a four-week output in about 55 ms; with unchanged inputs it reproduces the saved outlook exactly, and an override changes it.")

# ==========================================================================
# 11. DEMONSTRATION PLAN
# ==========================================================================
s = new_slide()
top = add_header(s, "10", "Demonstration", "A simple six-step walkthrough.")
steps = [
    ("1", "0:00", "Open app", "Start the dashboard and explain that it forecasts dengue cases one to four weeks ahead."),
    ("2", "0:45", "Region", "Choose Central Luzon. Show the predicted cases, expected range, and risk level."),
    ("3", "1:45", "National", "Open National overview. Explain that it compares all regions by risk level."),
    ("4", "2:45", "Results", "Open Model performance. Say Linear Regression had the lowest case-count error."),
    ("5", "3:45", "Scenario", "Change the latest reported cases and show how the four-week forecast changes. Then reset."),
    ("6", "5:00", "Limits", "Open About & methods. Explain the expected range, weather assumption, and limitations."),
]
# Column labels
col_y = top - 0.16
for label, x, w in (("Step", L + 0.12, 0.45), ("Time", L + 0.55, 0.6),
                    ("Move", L + 1.15, 1.05), ("What to do", L + 2.25, 5.2)):
    add_text(s, label, x, col_y, w, 0.2, size=7.8, color=MUTED, bold=True, caps=True)
add_line(s, L, col_y + 0.20, 7.42, col_y + 0.20, color=LINE, width=0.8)

row_h, row_gap = 0.62, 0.04
for i, (n, tm, head, detail) in enumerate(steps):
    y = top + 0.04 + i * (row_h + row_gap)
    add_rect(s, L, y, 6.75, row_h, fill=WHITE if i % 2 == 0 else TEAL_PALE)
    add_text(s, n, L + 0.14, y + 0.12, 0.32, 0.28, size=12.5, font=DISPLAY, bold=True, color=TEAL)
    add_text(s, tm, L + 0.55, y + 0.18, 0.58, 0.20, size=8.5, color=MUTED, bold=True)
    add_text(s, head, L + 1.15, y + 0.14, 1.06, 0.24, size=10.2, color=INK, bold=True)
    add_text(s, detail, L + 2.25, y + 0.08, 4.38, 0.52, size=8.9, color=INK_SOFT, spacing=1.04)
    add_line(s, L, y + row_h - 0.01, 7.47, y + row_h - 0.01, color=LINE, width=0.5)

# Live-model screenshot on the right
add_picture(s, ASSETS / "docs-run.png", 7.72, top - 0.08, 4.60, 3.66)
add_text(s, "Try a scenario · see a new forecast", 7.72, top + 3.64, 4.55, 0.22, size=8.8,
         color=TEAL, bold=True, caps=True)
add_rect(s, 7.72, top + 3.94, 4.60, 0.54, fill=TEAL_PALE, line=LINE, line_width=0.7)
add_text(s, "Same values: saved forecast   ·   Change values: explore a what-if forecast",
         7.86, top + 4.10, 4.35, 0.24, size=8.0, color=INK_SOFT, bold=True)

# Fallback strip
fy = top + 4.72
add_rect(s, L, fy, CW, 0.42, fill=TEAL_LIGHT)
add_rich(
    s,
    [("If the app has a problem  ", {"bold": True, "size": 8.6, "color": TEAL_DEEP}),
     ("use the screenshots and results in slides 7–10 to explain the completed system.", {"size": 8.6, "color": INK})],
    L + 0.18, fy + 0.11, CW - 0.36, 0.24, size=8.6,
)
add_footer(s, 11)
add_notes(s, "The six moves are launch, region, national, model, live inference, and methods. In the Run model tab, run once unchanged to show a zero delta, then set cases to 500 to show a non-zero delta and a risk change in weeks 2–3. The visual direction is a regional incident log, not a generic dashboard. Do not claim a venue rehearsal or prospective validation; the demo is a walkthrough of evidence that exists.")

# ==========================================================================
# 12. CONCLUSION
# ==========================================================================
s = new_slide()
top = add_header(s, "11", "Conclusion", "A usable signal, with its limits attached.")
cols2 = [
    ("What we built", [
        "A weekly dataset covering 17 Philippine regions.",
        "Four forecasts compared fairly, including a simple last-week forecast.",
        "A four-week forecast with an expected range and risk levels.",
        "A dashboard for a weekly regional briefing.",
    ]),
    ("What we learned", [
        "A simple linear model beat two tree ensembles.",
        "Persistence is a hard baseline on relative error.",
        "Absolute and relative metrics disagree; report both.",
        "Turning points are the failure mode, not average weeks.",
    ]),
    ("What comes next", [
        "Test the system with newly released health data.",
        "Try more advanced models designed for case counts.",
        "Use weather forecasts instead of holding weather constant.",
        "Improve how the system handles late or corrected reports.",
    ]),
]
for i, (head, items) in enumerate(cols2):
    x = L + i * 3.98
    add_text(s, head, x, top, 3.55, 0.32, size=13, color=TEAL, bold=True, caps=True)
    add_line(s, x, top + 0.36, x + 3.55, top + 0.36, color=LINE, width=0.9)
    for j, item in enumerate(items):
        add_text(s, item, x, top + 0.50 + j * 0.78, 3.55, 0.66, size=11.5, color=INK,
                 spacing=1.10)

add_rect(s, L, 5.78, CW, 0.92, fill=TEAL_DEEP)
add_text(s, "Questions", L + 0.32, 5.93, 3.0, 0.46, size=24, font=DISPLAY, bold=True,
         color=WHITE)
add_text(s, "Planning aid, not medical advice.", 8.0, 6.05, 4.3, 0.28, size=12,
         color=RGBColor(0xC9, 0xDF, 0xDA), align=PP_ALIGN.RIGHT)
add_text(s, "[Student Name]  ·  Course code  ·  1 December 2026", L, 6.86, 8.0, 0.22,
         size=9.5, color=MUTED)
add_footer(s, 12)
add_notes(s, "End on the prospective pilot: retrospective skill is necessary but not sufficient. The project's contribution is a reproducible, honestly evaluated baseline that a DOH pilot could test, not a finished operational system. Then stop talking and take questions.")

prs.save(DECK)
print(f"wrote {DECK} with {len(prs.slides)} slides")
