"""Philippine dengue early-warning dashboard.

Single-page Streamlit app for LGUs and community health teams. It reads the
prepared weekly panel, forecasts, and evaluation artifacts described in
``contracts.md``. The app is deliberately self-contained: no network calls and
no writes. The "Run model" tab loads the trained artifact and runs live
inference on demand through :mod:`src.inference`.
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.forecast import forecast_all
from src.inference import UPLOAD_REQUIRED_COLUMNS, forecast_live, validate_uploaded_weekly

# --------------------------------------------------------------------------
# Page and palette
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Dengue early warning · Philippines",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PALETTE = {
    "ink": "#1b1a15",
    "ink_soft": "#3d3a2f",
    "muted": "#6a6353",
    "teal": "#2f5a46",
    "teal_deep": "#1d3b2d",
    "teal_soft": "#e7efe7",
    "line": "#d8ceb8",
    "bg": "#ece5d3",
    "card": "#faf6ea",
    "neutral": "#6a6353",
    "amber_ink": "#8a5a12",
    "red_ink": "#9c3226",
    "green_ink": "#2f5a46",
}
FONT_STACK = (
    "'Helvetica Neue', Helvetica, Arial, 'Arial Narrow', sans-serif"
)
RISK_LEVELS = [label for _, _, label in config.RISK_TIERS]
HISTORY_WEEKS = 104

APP_CSS = """
<style>
:root {
  --ink: #1b1a15;
  --ink-soft: #3d3a2f;
  --muted: #6a6353;
  --teal: #2f5a46;
  --teal-deep: #1d3b2d;
  --teal-soft: #e7efe7;
  --line: #d8ceb8;
  --bg: #ece5d3;
  --card: #faf6ea;
  --stamp: #9c3226;
  --rule: #c9bda3;
}
html, body, .stApp, [data-testid="stAppViewContainer"] {
  font-family: "Helvetica Neue", Helvetica, Arial, "Arial Narrow", sans-serif;
}
.stApp { background: var(--bg); color: var(--ink); }
[data-testid="stHeader"] { background: rgba(236, 229, 211, 0.92); }
#MainMenu, footer, [data-testid="stDeployButton"] { display: none !important; }
.block-container {
  max-width: 1560px;
  padding-top: 1rem;
  padding-bottom: 1.8rem;
}
h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.02em; }
a { color: var(--teal); }
a:hover { color: var(--teal-deep); }

/* ---------- Tabs ---------- */
[data-testid="stTabs"] [role="tablist"] {
  display: flex;
  width: 100%;
  gap: 8px;
  padding: 7px;
  border: 1px solid var(--line);
  background: rgba(255, 255, 255, 0.32);
}
[data-testid="stTabs"] [data-testid="stTab"] {
  flex: 1 1 0;
  justify-content: center;
  min-width: 0;
  min-height: 42px;
  font-size: 0.86rem;
  font-weight: 650;
  padding: 0 12px;
  border: 1px solid transparent;
  border-radius: 2px;
  background: transparent;
  color: var(--ink-soft);
  transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
}
[data-testid="stTabs"] [data-testid="stTab"]:hover {
  background: rgba(14, 101, 94, 0.08);
  border-color: rgba(14, 101, 94, 0.26);
  color: var(--teal-deep);
}
[data-testid="stTabs"] [data-testid="stTab"][data-selected="true"],
[data-testid="stTabs"] [data-testid="stTab"][data-selected="true"] p {
  background: var(--teal);
  border-color: var(--teal);
  color: #ffffff;
}
[data-testid="stTabs"] .react-aria-SelectionIndicator {
  display: none;
}
@media (max-width: 850px) {
  [data-testid="stTabs"] [role="tablist"] { gap: 4px; padding: 4px; }
  [data-testid="stTabs"] [data-testid="stTab"] { padding: 0 7px; min-height: 38px; }
  [data-testid="stTabs"] [data-testid="stTab"] p { font-size: 0.62rem; letter-spacing: 0.055em; }
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background: #fbfdfc;
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-top: 1.15rem;
}
.side-brand {
  background: linear-gradient(155deg, #0e5c55 0%, #093f3b 100%);
  border-radius: 14px;
  color: #ffffff;
  padding: 17px 17px 15px;
  margin: 0 0 20px;
  box-shadow: 0 4px 14px rgba(9, 63, 59, 0.14);
}
.side-brand .mark {
  color: #b9dcd6;
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.18em;
  text-transform: uppercase;
}
.side-brand .name {
  font-size: 1.16rem;
  font-weight: 700;
  letter-spacing: -0.015em;
  line-height: 1.2;
  margin-top: 5px;
}
.side-brand .sub {
  color: #d8eae6;
  font-size: 0.76rem;
  line-height: 1.45;
  margin-top: 7px;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  color: var(--ink-soft);
  font-size: 0.79rem;
  font-weight: 650;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {
  border-radius: 10px;
}
.status-card {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 12px;
  margin: 16px 0 10px;
  padding: 12px 14px 10px;
}
.status-title {
  color: var(--muted);
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  margin-bottom: 6px;
}
.status-row {
  align-items: baseline;
  border-top: 1px dashed #e8efec;
  display: flex;
  gap: 10px;
  justify-content: space-between;
  padding: 5px 0;
}
.status-row:first-of-type { border-top: none; }
.status-k { color: var(--muted); font-size: 0.72rem; }
.status-v {
  color: var(--ink);
  font-size: 0.72rem;
  font-weight: 650;
  text-align: right;
}
.side-note {
  color: var(--muted);
  font-size: 0.71rem;
  line-height: 1.5;
  margin-top: 12px;
}
[data-testid="stSidebar"] [data-testid="stDownloadButton"] button {
  border-radius: 10px;
  font-weight: 650;
}

/* ---------- Hero ---------- */
.hero {
  align-items: flex-start;
  border-bottom: 1px solid var(--line);
  display: flex;
  flex-wrap: wrap;
  gap: 22px;
  justify-content: space-between;
  margin-bottom: 20px;
  padding: 2px 0 19px;
}
.eyebrow {
  color: var(--teal);
  font-size: 0.68rem;
  font-weight: 750;
  letter-spacing: 0.16em;
  text-transform: uppercase;
}
.hero h1 {
  font-size: clamp(2rem, 3.2vw, 2.8rem);
  font-weight: 750;
  line-height: 1.04;
  margin: 7px 0 9px;
}
.hero p {
  color: var(--ink-soft);
  font-size: 0.96rem;
  line-height: 1.55;
  margin: 0;
  max-width: 690px;
}
.hero-side {
  align-items: flex-end;
  display: flex;
  flex-direction: column;
  gap: 7px;
  padding-top: 6px;
}
.pill {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 999px;
  color: var(--ink-soft);
  font-size: 0.73rem;
  padding: 5px 11px;
  white-space: nowrap;
}
.pill .dot {
  background: var(--teal);
  border-radius: 50%;
  display: inline-block;
  height: 6px;
  margin-right: 6px;
  vertical-align: 1px;
  width: 6px;
}

/* ---------- Region heading ---------- */
.region-head {
  align-items: flex-end;
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  justify-content: space-between;
  margin: 4px 0 13px;
}
.region-head h2 {
  font-size: 1.55rem;
  font-weight: 720;
  line-height: 1.15;
  margin: 3px 0 0;
}
.region-meta {
  color: var(--muted);
  font-size: 0.78rem;
  line-height: 1.5;
  padding-bottom: 2px;
  text-align: right;
}

/* ---------- KPI cards ---------- */
.kpi-grid {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  margin: 6px 0 22px;
}
.kpi-card {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  box-shadow: 0 1px 2px rgba(16, 42, 44, 0.04);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  min-height: 132px;
  padding: 15px 15px 13px;
}
.kpi-label {
  color: var(--muted);
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  line-height: 1.35;
  text-transform: uppercase;
}
.kpi-value {
  color: var(--ink);
  font-size: 1.9rem;
  font-variant-numeric: tabular-nums;
  font-weight: 730;
  letter-spacing: -0.03em;
  line-height: 1.05;
  margin-top: 10px;
}
.kpi-value .unit {
  color: var(--muted);
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0;
  margin-left: 4px;
}
.kpi-sub {
  color: var(--muted);
  font-size: 0.73rem;
  line-height: 1.42;
  margin-top: 8px;
}
.kpi-sub strong { color: var(--ink-soft); font-weight: 650; }
.badge {
  border-radius: 999px;
  display: inline-flex;
  align-items: center;
  font-size: 0.75rem;
  font-weight: 720;
  letter-spacing: 0.01em;
  line-height: 1;
  padding: 5px 10px;
  white-space: nowrap;
}
.badge-lg {
  font-size: 0.98rem;
  padding: 8px 13px;
}
.badge-outline {
  background: transparent !important;
  border: 1px solid currentColor;
}

/* ---------- Section headings ---------- */
.section-head {
  align-items: flex-end;
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  justify-content: space-between;
  margin: 7px 0 11px;
}
.section-head h3 {
  font-size: 1.04rem;
  font-weight: 700;
  margin: 0 0 3px;
}
.section-head p {
  color: var(--muted);
  font-size: 0.81rem;
  line-height: 1.45;
  margin: 0;
  max-width: 860px;
}
.section-note {
  color: var(--muted);
  font-size: 0.72rem;
  line-height: 1.4;
}
.chart-note {
  color: var(--muted);
  font-size: 0.72rem;
  line-height: 1.45;
  margin: 7px 1px 17px;
}
.scroll-hint {
  color: var(--muted);
  display: none;
  font-size: 0.7rem;
  line-height: 1.4;
  margin: -9px 1px 15px;
}

/* ---------- Charts ---------- */
[data-testid="stPlotlyChart"], .stPlotlyChart {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 14px;
  box-sizing: border-box;
  padding: 7px 9px 8px;
}

/* ---------- Tables ---------- */
.table-wrap {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 12px;
  overflow-x: auto;
  overflow-y: visible;
  -webkit-overflow-scrolling: touch;
}
.table-scroll {
  max-height: none;
  overflow-y: visible;
}
table.ph {
  border-collapse: collapse;
  font-size: 0.82rem;
  width: 100%;
}
.ph thead th {
  background: #f7faf8;
  border-bottom: 1px solid var(--line);
  color: var(--muted);
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.07em;
  padding: 10px 12px;
  position: sticky;
  text-align: left;
  text-transform: uppercase;
  top: 0;
  white-space: nowrap;
  z-index: 1;
}
.ph tbody td {
  border-bottom: 1px solid #edf3f0;
  color: var(--ink-soft);
  padding: 9px 12px;
  vertical-align: middle;
}
.ph tbody tr:last-child td { border-bottom: none; }
.ph tbody tr:hover td { background: #f9fbfa; }
.ph td.num, .ph th.num {
  font-variant-numeric: tabular-nums;
  text-align: right;
  white-space: nowrap;
}
.ph td.name { color: var(--ink); font-weight: 650; }
.ph td.nowrap { white-space: nowrap; }
.cell-sub {
  color: var(--muted);
  display: block;
  font-size: 0.69rem;
  font-weight: 450;
  margin-top: 2px;
}
.chip {
  background: var(--teal-soft);
  border-radius: 999px;
  color: var(--teal);
  display: inline-block;
  font-size: 0.61rem;
  font-weight: 750;
  letter-spacing: 0.05em;
  padding: 2px 7px;
  text-transform: uppercase;
  vertical-align: 1px;
  white-space: nowrap;
}
.chip.gray { background: #eef2f0; color: var(--muted); }
.risk-chip {
  border-radius: 999px;
  display: inline-block;
  font-size: 0.7rem;
  font-weight: 720;
  line-height: 1;
  padding: 4px 9px;
  white-space: nowrap;
}
.pct-up { color: #b3261e; font-weight: 650; }
.pct-down { color: #176b5d; font-weight: 650; }
.pct-flat { color: var(--muted); font-weight: 600; }

/* ---------- Small metric strip ---------- */
.summary-band {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  margin: 5px 0 17px;
}
.summary-item {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 12px 14px;
}
.summary-label {
  color: var(--muted);
  font-size: 0.65rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.summary-value {
  color: var(--ink);
  font-size: 1.12rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.2;
  margin-top: 5px;
}
.summary-value.small { font-size: 0.93rem; }

/* ---------- Methodology ---------- */
.method-grid {
  display: grid;
  gap: 13px;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  margin-top: 4px;
}
.method-card {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 18px 20px 16px;
}
.method-card.wide { grid-column: 1 / -1; }
.method-card.ethics {
  background: #fffaf5;
  border-color: #efd9c6;
}
.method-card h4 {
  font-size: 0.94rem;
  font-weight: 720;
  margin: 0 0 8px;
}
.method-card p, .method-card li {
  color: var(--ink-soft);
  font-size: 0.84rem;
  line-height: 1.62;
}
.method-card p { margin: 0 0 8px; }
.method-card p:last-child { margin-bottom: 0; }
.method-card ul { margin: 5px 0 0; padding-left: 1.1rem; }
.method-card li { margin-bottom: 5px; }
.kicker {
  color: var(--teal);
  font-size: 0.62rem;
  font-weight: 750;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin-bottom: 5px;
}
.ethics .kicker { color: #a35410; }
.risk-key {
  border-collapse: collapse;
  font-size: 0.79rem;
  margin: 4px 0 9px;
  width: 100%;
}
.risk-key td {
  border-bottom: 1px solid #edf3f0;
  padding: 6px 4px;
  vertical-align: middle;
}
.risk-key tr:last-child td { border-bottom: none; }
.risk-key td:last-child { text-align: right; }

/* ---------- Footer ---------- */
.app-footer {
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: 0.71rem;
  line-height: 1.55;
  margin-top: 28px;
  padding-top: 13px;
}
.app-footer strong { color: var(--ink-soft); font-weight: 650; }

/* ---------- Tabs ---------- */
[data-testid="stTabs"] [role="tablist"] {
  border-bottom: 1px solid var(--line);
  gap: 4px;
}
[data-testid="stTabs"] [data-testid="stTab"] {
  font-size: 0.86rem;
  font-weight: 650;
  padding-left: 4px;
  padding-right: 4px;
}
[data-testid="stTabs"] [data-testid="stTab"][data-selected="true"],
[data-testid="stTabs"] [data-testid="stTab"][data-selected="true"] *,
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] * {
  color: #ffffff !important;
}
[data-testid="stTabs"] .react-aria-SelectionIndicator {
  background-color: var(--teal);
}
[data-testid="stHeaderActionElements"] { display: none !important; }

/* ---------- Responsive ---------- */
@media (max-width: 1180px) {
  .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .summary-band { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 900px) {
  .method-grid { grid-template-columns: 1fr; }
  .hero { gap: 12px; }
  .hero-side { align-items: flex-start; flex-direction: row; flex-wrap: wrap; padding-top: 0; }
  .region-meta { text-align: left; }
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi-card:last-child { grid-column: 1 / -1; }
  .scroll-hint { display: block; }
}
@media (max-width: 1100px) {
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 0.8rem !important; }
  [data-testid="stColumn"], [data-testid="column"] {
    flex: 1 1 100% !important;
    min-width: 100% !important;
    width: 100% !important;
  }
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi-card:last-child { grid-column: 1 / -1; }
}
@media (max-width: 760px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi-card:last-child { grid-column: 1 / -1; }
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .hero h1 { font-size: 1.95rem; }
  .region-head h2 { font-size: 1.3rem; }
  .ph { font-size: 0.74rem; }
  .ph thead th {
    font-size: 0.6rem;
    padding: 8px 7px;
    white-space: normal;
  }
  .ph tbody td { padding: 8px 7px; }
  .risk-chip { font-size: 0.64rem; padding: 4px 7px; }
  .scroll-hint { display: block; }
}
@media (max-width: 520px) {
  .kpi-grid { grid-template-columns: 1fr; }
  .kpi-card:last-child { grid-column: auto; }
  .summary-band { grid-template-columns: 1fr; }
  .kpi-value { font-size: 1.75rem; }
  .table-scroll { max-height: none; }
}
/* ---------- Incident-logbook world ---------- */
::selection { background: var(--stamp); color: #faf6ea; }
.hero {
  border-bottom: 2px solid var(--ink);
  padding: 0 0 12px;
  margin-bottom: 14px;
  align-items: flex-end;
}
.hero h1 {
  font-size: 1.9rem;
  font-weight: 760;
  letter-spacing: -0.005em;
  line-height: 1.05;
  margin: 0 0 6px;
}
.hero p { font-size: 0.9rem; line-height: 1.5; max-width: 760px; }
.hero-meta {
  border-top: 1px solid var(--ink);
  color: var(--muted);
  font-size: 0.66rem;
  letter-spacing: 0.14em;
  line-height: 1.8;
  padding-top: 7px;
  text-align: right;
  text-transform: uppercase;
}
.side-brand {
  background: transparent;
  border-top: 3px solid var(--ink);
  border-radius: 0;
  box-shadow: none;
  color: var(--ink);
  padding: 9px 0 0;
}
.side-brand .mark { color: var(--stamp); font-size: 0.6rem; letter-spacing: 0.16em; }
.side-brand .name {
  font-size: 1rem;
  font-weight: 760;
  letter-spacing: 0.01em;
  margin-top: 4px;
  text-transform: uppercase;
}
.side-brand .sub { color: var(--muted); font-size: 0.72rem; margin-top: 5px; }
[data-testid="stSidebar"] { background: #f5efe0; border-right: 1px solid var(--rule); }
.status-card {
  background: transparent;
  border: 0;
  border-bottom: 1px solid var(--rule);
  border-top: 1px solid var(--ink);
  border-radius: 0;
  margin: 14px 0 8px;
  padding: 8px 0 6px;
}
.status-row { border-top: 1px dotted var(--rule); padding: 4px 0; }
.status-title { color: var(--ink-soft); letter-spacing: 0.14em; }
.side-note { color: var(--muted); font-size: 0.69rem; }
.kpi-grid {
  border-bottom: 1px solid var(--rule);
  border-top: 2px solid var(--ink);
  gap: 0;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  margin: 8px 0 22px;
  padding: 0;
}
.kpi-card {
  background: transparent;
  border: 0;
  border-left: 1px solid var(--rule);
  border-radius: 0;
  box-shadow: none;
  min-height: 0;
  padding: 11px 16px 13px;
}
.kpi-card:first-child { border-left: 0; padding-left: 0; }
.kpi-label { color: var(--muted); font-size: 0.61rem; letter-spacing: 0.13em; }
.kpi-value { font-size: 1.75rem; letter-spacing: -0.01em; margin-top: 8px; }
.kpi-value .unit { font-size: 0.68rem; letter-spacing: 0.06em; text-transform: uppercase; }
.kpi-sub { color: var(--muted); font-size: 0.71rem; }
.badge {
  border: 1px solid currentColor;
  border-radius: 0;
  font-size: 0.65rem;
  letter-spacing: 0.1em;
  padding: 5px 8px;
  text-transform: uppercase;
}
.badge-lg {
  border: 3px double currentColor;
  font-size: 0.86rem;
  letter-spacing: 0.12em;
  padding: 8px 12px;
  transform: rotate(-1.5deg);
}
.section-head {
  align-items: baseline;
  border-top: 1px solid var(--ink);
  padding-top: 8px;
}
.section-head h3 { font-size: 1rem; letter-spacing: 0.01em; }
.section-head p { font-size: 0.79rem; }
.section-note { font-size: 0.68rem; letter-spacing: 0.04em; }
.region-head { margin-top: 8px; }
.region-head h2 { font-size: 1.6rem; font-weight: 760; }
[data-testid="stTabs"] [data-testid="stTab"] p {
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}
[data-testid="stTabs"] { border-bottom: 1px solid var(--rule); }
[data-testid="stSidebar"] [data-testid="stDownloadButton"] button,
[data-testid="stButton"] button,
[data-testid="stFormSubmitButton"] button {
  border-radius: 0;
  font-weight: 700;
  letter-spacing: 0.03em;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div,
[data-testid="stTextInput"] > div > div {
  border-radius: 0;
}
.ph thead th { border-bottom: 1px solid var(--ink); }
.ph tbody td { border-bottom: 1px dotted var(--rule); }
[data-testid="stPlotlyChart"], .stPlotlyChart {
  background: var(--card);
  border: 1px solid var(--rule);
  border-radius: 0;
}
.table-wrap {
  background: var(--card);
  border: 1px solid var(--rule);
  border-radius: 0;
}
.ph thead th { background: #f1e9d7; }
.method-card {
  background: transparent;
  border: 1px solid var(--rule);
  border-radius: 0;
  border-top: 2px solid var(--ink);
  box-shadow: none;
}
[data-testid="stForm"] {
  background: transparent;
  border: 1px solid var(--rule);
  border-radius: 0;
  padding: 1rem 1.1rem 1.1rem;
}
[data-testid="stAlert"] {
  background: #efe9d8;
  border: 1px solid var(--rule);
  border-radius: 0;
  color: var(--ink);
}
[data-testid="stAlert"] p { color: var(--ink); }
[data-testid="stSidebar"] [data-testid="stDownloadButton"] button {
  background: var(--ink);
  border: 1px solid var(--ink);
  color: #f5efe0;
}
[data-testid="stSidebar"] [data-testid="stDownloadButton"] button:hover {
  background: var(--teal-deep);
  border-color: var(--teal-deep);
  color: #f5efe0;
}
.risk-chip { border-radius: 0; letter-spacing: 0.07em; text-transform: uppercase; }

@media (max-width: 1180px) {
  .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .kpi-card:nth-child(4) { border-left: 0; padding-left: 0; }
}
@media (max-width: 900px) {
  .hero { align-items: flex-start; }
  .hero-meta { text-align: left; }
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi-card:nth-child(odd) { border-left: 0; padding-left: 0; }
}
@media (max-width: 520px) {
  .kpi-grid { grid-template-columns: 1fr; }
  .kpi-card { border-left: 0; padding-left: 0; }
  .kpi-card + .kpi-card { border-top: 1px solid var(--rule); }
  .hero h1 { font-size: 1.6rem; }
}
</style>
"""

st.markdown(APP_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Artifact loading (cached, keyed by mtime so concurrent refreshes are seen)
# --------------------------------------------------------------------------
def _stamp(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


@st.cache_data(show_spinner=False)
def _read_csv(path_str: str, stamp: int) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def _read_json(path_str: str, stamp: int) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def _load_csv_artifact(path: Path) -> tuple[pd.DataFrame | None, str | None]:
    stamp = _stamp(path)
    if stamp is None:
        return None, f"`{_relative(path)}` was not found."
    try:
        return _read_csv(str(path), stamp), None
    except Exception as exc:  # noqa: BLE001 - surfaced to the user, never a traceback
        return None, f"Could not read `{_relative(path)}`: {type(exc).__name__}: {exc}"


def _load_json_artifact(path: Path) -> tuple[dict | None, str | None]:
    stamp = _stamp(path)
    if stamp is None:
        return None, f"`{_relative(path)}` was not found."
    try:
        payload = _read_json(str(path), stamp)
    except Exception as exc:  # noqa: BLE001
        return None, f"Could not read `{_relative(path)}`: {type(exc).__name__}: {exc}"
    if not isinstance(payload, dict):
        return None, f"`{_relative(path)}` did not contain a JSON object."
    return payload, None


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(config.ROOT))
    except ValueError:
        return str(path)


def _latest_refresh(paths: list[Path]) -> datetime | None:
    stamps: list[float] = []
    for path in paths:
        try:
            stamps.append(path.stat().st_mtime)
        except OSError:
            continue
    if not stamps:
        return None
    return datetime.fromtimestamp(max(stamps))


def _normalise_weekly(frame: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    required = {"region", "year", "week", "date", "cases"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        return None, f"Weekly panel is missing required columns: {', '.join(missing)}."
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["cases"] = pd.to_numeric(data["cases"], errors="coerce")
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data["week"] = pd.to_numeric(data["week"], errors="coerce")
    data["region"] = data["region"].astype(str).str.strip()
    data = data.dropna(subset=["region", "date", "cases"])
    data = data[data["cases"] >= 0]
    data = data.sort_values(["region", "date"]).drop_duplicates(
        subset=["region", "date"], keep="last"
    )
    if data.empty:
        return None, "Weekly panel has no usable rows."
    return data.reset_index(drop=True), None


def _tier_from_score(score: object) -> str | None:
    try:
        value = int(float(score))
    except (TypeError, ValueError):
        return None
    for low, high, label in config.RISK_TIERS:
        if low <= value <= high:
            return label
    return None


def _normalise_forecasts(frame: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    required = {"region", "horizon", "forecast_date", "forecast_cases", "lower", "upper"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        return None, f"Forecast file is missing required columns: {', '.join(missing)}."
    data = frame.copy()
    data["region"] = data["region"].astype(str).str.strip()
    for column in ("horizon", "forecast_cases", "lower", "upper",
                   "trailing_avg4", "pct_change", "risk_score", "level_ratio"):
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in ("iso_year", "iso_week"):
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data["forecast_date"] = pd.to_datetime(data["forecast_date"], errors="coerce")
    data = data.dropna(subset=["region", "horizon", "forecast_date",
                               "forecast_cases", "lower", "upper"])
    data["horizon"] = data["horizon"].astype(int)
    data = data[data["horizon"].between(min(config.HORIZONS), max(config.HORIZONS))]
    data["forecast_cases"] = data["forecast_cases"].clip(lower=0)
    data["lower"] = data["lower"].clip(lower=0)
    data["upper"] = data["upper"].clip(lower=0)
    data["lower"], data["upper"] = (
        np.minimum(data["lower"], data["upper"]),
        np.maximum(data["lower"], data["upper"]),
    )

    canonical = {label.lower(): label for label in RISK_LEVELS}
    if "risk_level" in data.columns:
        levels = data["risk_level"].astype(str).str.strip().map(
            lambda value: canonical.get(value.lower())
        )
    else:
        levels = pd.Series([None] * len(data), index=data.index, dtype=object)
    if "risk_score" in data.columns:
        derived = data["risk_score"].map(_tier_from_score)
        levels = levels.where(levels.notna(), derived)
    data["risk_level"] = levels

    if "pct_change" not in data.columns and "trailing_avg4" in data.columns:
        data["pct_change"] = (
            (data["forecast_cases"] - data["trailing_avg4"])
            / data["trailing_avg4"].clip(lower=1.0)
            * 100
        )

    data = data.sort_values(["region", "horizon"]).drop_duplicates(
        subset=["region", "horizon"], keep="last"
    )
    if data.empty:
        return None, "Forecast file has no usable rows."
    return data.reset_index(drop=True), None


# --------------------------------------------------------------------------
# Load once per run; cached by file modification time
# --------------------------------------------------------------------------
weekly_raw, weekly_read_error = _load_csv_artifact(config.REGIONAL_WEEKLY_CSV)
weekly: pd.DataFrame | None = None
weekly_error = weekly_read_error
if weekly_raw is not None:
    weekly, schema_error = _normalise_weekly(weekly_raw)
    if schema_error:
        weekly_error = schema_error
    elif weekly is not None:
        weekly = weekly.loc[
            weekly["date"] <= pd.Timestamp(config.DEMO_CUTOFF)
        ].copy()
        if weekly.empty:
            weekly_error = "No weekly records exist on or before the configured demo cutoff."

forecasts_raw, forecast_read_error = _load_csv_artifact(config.FORECASTS_CSV)
forecasts: pd.DataFrame | None = None
forecasts_error = forecast_read_error
if forecasts_raw is not None:
    forecasts, schema_error = _normalise_forecasts(forecasts_raw)
    if schema_error:
        forecasts_error = schema_error

metrics, metrics_error = _load_json_artifact(config.METRICS_JSON)
if metrics is not None:
    models_block = metrics.get("models")
    if not isinstance(models_block, dict) or not models_block:
        metrics = None
        metrics_error = "`models/metrics.json` has no usable `models` block."

test_predictions_raw, _test_read_error = _load_csv_artifact(config.TEST_PREDICTIONS_CSV)
test_predictions: pd.DataFrame | None = None
if test_predictions_raw is not None and "date" in test_predictions_raw.columns:
    test_predictions = test_predictions_raw.copy()
    test_predictions["date"] = pd.to_datetime(test_predictions["date"], errors="coerce")
    test_predictions = test_predictions.dropna(subset=["date"]).sort_values("date")

_best_value = metrics.get("best_model") if metrics else None
BEST_MODEL = str(_best_value) if _best_value else ""
BEST_LABEL = (
    config.MODEL_LABELS.get(
        BEST_MODEL, BEST_MODEL.replace("_", " ").title()
    )
    if BEST_MODEL
    else None
)

# The saved forecast artifact is a current outlook and therefore starts in
# 2026. Classroom mode rebuilds an in-memory outlook from 2024-only history,
# so every visible dashboard tab demonstrates a genuine 2025 forecast.
if weekly is not None and weekly_error is None:
    try:
        interval_quantiles, _ = _load_json_artifact(
            config.MODEL_DIR / "interval_quantiles.json"
        )
        if not isinstance(interval_quantiles, dict):
            raise ValueError("interval quantiles are invalid")
        demo_forecasts = forecast_all(
            weekly=weekly,
            quantiles=interval_quantiles,
            metrics=metrics or {},
        )
        forecasts, demo_forecast_error = _normalise_forecasts(demo_forecasts)
        if demo_forecast_error:
            forecasts_error = demo_forecast_error
    except Exception as exc:  # noqa: BLE001 - artifact failure is shown in the app
        forecasts = None
        forecasts_error = (
            "Could not build the 2025 classroom outlook "
            f"({type(exc).__name__})."
        )


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def _prettify(value: object) -> str:
    text = str(value).replace("_", " ").strip()
    return text.title() if text else "Unavailable"


def _fmt_int(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    return f"{number:,.0f}"


def _fmt_float(value: object, digits: int = 1, suffix: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    return f"{number:,.{digits}f}{suffix}"


def _fmt_pct(value: object, signed: bool = True) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    return f"{number:+.1f}%" if signed else f"{number:.1f}%"


def _safe_float(value: object, default: float = float("inf")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _pct_html(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return '<span class="pct-flat">—</span>'
    if not np.isfinite(number):
        return '<span class="pct-flat">—</span>'
    if number > 0.05:
        css = "pct-up"
    elif number < -0.05:
        css = "pct-down"
    else:
        css = "pct-flat"
    return f'<span class="{css}">{html.escape(_fmt_pct(number))}</span>'


def _short_date(value: object) -> str:
    if value is None or pd.isna(value):
        return "—"
    try:
        return pd.Timestamp(value).strftime("%d %b %Y")
    except (TypeError, ValueError):
        return "—"


def _week_tag(year: object, week: object, date: object = None) -> str:
    try:
        if year is not None and week is not None and pd.notna(year) and pd.notna(week):
            year_i, week_i = int(float(year)), int(float(week))
            if 1 <= week_i <= 53:
                return f"{year_i}-W{week_i:02d}"
    except (TypeError, ValueError):
        pass
    if date is not None and not pd.isna(date):
        iso = pd.Timestamp(date).isocalendar()
        return f"{iso.year}-W{iso.week:02d}"
    return "—"


def _row_week_tag(row: pd.Series) -> str:
    year = row.get("iso_year", row.get("year"))
    week = row.get("iso_week", row.get("week"))
    return _week_tag(year, week, row.get("date", row.get("forecast_date")))


def _risk_color(level: object) -> str:
    if isinstance(level, str):
        normalized = " ".join(level.strip().split()).title()
        if normalized in config.RISK_COLORS:
            return config.RISK_COLORS[normalized]
    return PALETTE["neutral"]


def _luminance(hex_color: str) -> float:
    value = str(hex_color).lstrip("#")
    if len(value) == 3:
        value = "".join(character * 2 for character in value)
    if len(value) != 6:
        return 0.0
    try:
        channels = [int(value[index:index + 2], 16) / 255 for index in (0, 2, 4)]
    except ValueError:
        return 0.0
    linear = [
        channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_ratio(first: str, second: str) -> float:
    lighter, darker = sorted(
        (_luminance(first), _luminance(second)), reverse=True
    )
    return (lighter + 0.05) / (darker + 0.05)


def _text_on(hex_color: str) -> str:
    """Pick the higher-contrast text colour for a solid risk badge."""
    white = _contrast_ratio(hex_color, "#ffffff")
    ink = _contrast_ratio(hex_color, PALETTE["ink"])
    return "#ffffff" if white >= ink else PALETTE["ink"]


def _risk_ink(level: object) -> str:
    """Accessible text colour for a tinted risk chip."""
    if isinstance(level, str):
        normalized = " ".join(level.strip().split()).title()
        return {
            "Low": "#1f5c24",
            "Moderate": "#7a5200",
            "High": "#9a4300",
            "Very High": "#991b1b",
        }.get(normalized, PALETTE["ink_soft"])
    return PALETTE["ink_soft"]


def _rgba(hex_color: str, alpha: float) -> str:
    value = str(hex_color).lstrip("#")
    if len(value) == 3:
        value = "".join(character * 2 for character in value)
    try:
        red, green, blue = (int(value[index:index + 2], 16) for index in (0, 2, 4))
    except (ValueError, StopIteration):
        red, green, blue = (100, 118, 120)
    return f"rgba({red},{green},{blue},{max(0.0, min(1.0, alpha)):.3f})"


def _risk_badge(level: object, large: bool = False) -> str:
    if not isinstance(level, str) or not level.strip():
        level = "Not available"
    color = _risk_color(level)
    size = " badge-lg" if large else ""
    return (
        f'<span class="badge{size}" style="background:transparent;color:{color}">'
        f"{html.escape(str(level))}</span>"
    )


def _risk_chip(level: object) -> str:
    if not isinstance(level, str) or not level.strip():
        level = "Not available"
    color = _risk_color(level)
    return (
        f'<span class="risk-chip" style="background:{_rgba(color, 0.14)};'
        f'color:{_risk_ink(level)};border:1px solid {_rgba(color, 0.34)}">'
        f"{html.escape(str(level))}</span>"
    )


def _region_name(region: str) -> str:
    return config.REGION_NAMES.get(region, region)


def _display_label(region: str) -> str:
    name = _region_name(region)
    if name == region and region not in config.REGION_NAMES:
        return region
    return name


def _selected_forecasts(region: str) -> pd.DataFrame:
    if forecasts is None:
        return pd.DataFrame()
    subset = forecasts[forecasts["region"] == region].copy()
    return subset.sort_values("horizon").reset_index(drop=True)


def _selected_history(region: str) -> pd.DataFrame:
    if weekly is None:
        return pd.DataFrame()
    subset = weekly[weekly["region"] == region].copy()
    return subset.sort_values("date").reset_index(drop=True)


def _national_frame(horizon: int) -> pd.DataFrame:
    if forecasts is None:
        return pd.DataFrame()
    subset = forecasts[forecasts["horizon"] == horizon].copy()
    if subset.empty:
        return subset
    subset["_risk_order"] = pd.to_numeric(
        subset.get("risk_score", pd.Series(np.nan, index=subset.index)),
        errors="coerce",
    ).fillna(-1)
    subset["_risk_level_order"] = subset["risk_level"].map(
        {label: index for index, label in enumerate(["Low", "Moderate", "High", "Very High"])}
    ).fillna(-1)
    return subset.sort_values(
        ["_risk_order", "_risk_level_order", "forecast_cases"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def _artifact_error(path: Path, command: str, what: str, detail: str | None = None) -> None:
    st.error(f"**{what} is unavailable.** Expected `{_relative(path)}`.")
    if detail:
        st.caption(detail)
    st.code(command, language="bash")


def _summary_band(items: list[tuple[str, str, bool]]) -> None:
    cells = "".join(
        f'<div class="summary-item"><div class="summary-label">{html.escape(label)}</div>'
        f'<div class="summary-value{" small" if small else ""}">{value}</div></div>'
        for label, value, small in items
    )
    st.markdown(f'<div class="summary-band">{cells}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Chart builders
# --------------------------------------------------------------------------
def _base_plot_layout(fig: go.Figure, height: int, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        template=None,
        height=height,
        margin=margin or {"l": 4, "r": 12, "t": 30, "b": 4},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#faf6ea",
        font={"family": FONT_STACK, "size": 12, "color": PALETTE["ink"]},
        hoverlabel={
            "bgcolor": "#ffffff",
            "bordercolor": PALETTE["line"],
            "font": {"family": FONT_STACK, "size": 12, "color": PALETTE["ink"]},
        },
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": PALETTE["ink_soft"]},
            "itemsizing": "constant",
        },
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor=PALETTE["line"],
        ticks="outside",
        ticklen=3,
        tickcolor=PALETTE["line"],
        tickfont={"size": 10.5, "color": PALETTE["muted"]},
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#e9f0ed",
        gridwidth=1,
        zeroline=False,
        showline=False,
        ticks="",
        tickfont={"size": 10.5, "color": PALETTE["muted"]},
        automargin=True,
    )
    return fig


def _build_region_chart(
    history: pd.DataFrame,
    region_forecasts: pd.DataFrame,
    origin: pd.Timestamp | None,
) -> go.Figure:
    fig = go.Figure()
    hist = history.tail(HISTORY_WEEKS) if not history.empty else history

    if not hist.empty:
        tags = [_row_week_tag(row) for _, row in hist.iterrows()]
        fig.add_trace(
            go.Scatter(
                x=hist["date"],
                y=hist["cases"],
                mode="lines",
                name="Observed",
                line={"color": PALETTE["teal"], "width": 2.4},
                customdata=tags,
                hovertemplate=(
                    "Week %{customdata}<br><b>%{y:,.0f}</b> cases"
                    "<extra>Observed</extra>"
                ),
                legendrank=1,
            )
        )

    if not region_forecasts.empty:
        forecast_x = list(region_forecasts["forecast_date"])
        forecast_y = list(region_forecasts["forecast_cases"])
        upper = list(region_forecasts["upper"])
        lower = list(region_forecasts["lower"])
        tags = [_row_week_tag(row) for _, row in region_forecasts.iterrows()]

        if not hist.empty and origin is not None:
            origin_cases = float(hist["cases"].iloc[-1])
            forecast_x = [origin] + forecast_x
            forecast_y = [origin_cases] + forecast_y
            upper = [origin_cases] + upper
            lower = [origin_cases] + lower
            tags = [_row_week_tag(hist.iloc[-1])] + tags

        fig.add_trace(
            go.Scatter(
                x=list(forecast_x) + list(reversed(forecast_x)),
                y=list(upper) + list(reversed(lower)),
                fill="toself",
                fillcolor=_rgba(PALETTE["teal"], 0.13),
                line={"width": 0, "color": _rgba(PALETTE["teal"], 0.45)},
                hoverinfo="skip",
                name="80% interval",
                legendrank=3,
                showlegend=True,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast_x,
                y=forecast_y,
                mode="lines+markers",
                name="Forecast",
                line={"color": PALETTE["teal_deep"], "width": 2.4, "dash": "dot"},
                marker={
                    "size": 6,
                    "color": PALETTE["teal_deep"],
                    "line": {"color": "#ffffff", "width": 1},
                },
                customdata=list(zip(tags, lower, upper)),
                hovertemplate=(
                    "Forecast %{customdata[0]}<br><b>%{y:,.0f}</b> cases"
                    "<br>80% interval %{customdata[1]:,.0f}–%{customdata[2]:,.0f}"
                    "<extra></extra>"
                ),
                legendrank=2,
            )
        )

        if origin is not None:
            fig.add_vline(
                x=origin,
                line_width=1,
                line_dash="dot",
                line_color="#8ba39f",
                annotation_text="Forecast origin",
                annotation_position="bottom right",
                annotation_font={"size": 10, "color": PALETTE["muted"]},
                annotation_bgcolor="rgba(255,255,255,0.88)",
                annotation_borderpad=2,
            )

    _base_plot_layout(fig, height=438, margin={"l": 62, "r": 18, "t": 34, "b": 42})
    fig.update_xaxes(
        tickformat="%b %Y",
        dtick="M12",
        title=None,
    )
    fig.update_yaxes(
        title={"text": "Weekly cases", "font": {"size": 11, "color": PALETTE["muted"]}},
        rangemode="tozero",
        tickformat=",",
    )
    return fig


def _build_national_chart(national: pd.DataFrame) -> go.Figure:
    data = national.copy()
    data["_label"] = data["region"].map(_short_region)
    data["_color"] = data["risk_level"].map(_risk_color)
    display = data.sort_values(
        ["_risk_order", "_risk_level_order", "forecast_cases"],
        ascending=[True, True, True],
    )

    fig = go.Figure(
        go.Bar(
            x=display["forecast_cases"],
            y=display["_label"],
            orientation="h",
            marker={"color": display["_color"], "line": {"width": 0}},
            text=[_fmt_int(value) for value in display["forecast_cases"]],
            textposition="outside",
            cliponaxis=False,
            textfont={"size": 9.5, "color": PALETTE["ink_soft"]},
            name="Forecast cases",
            showlegend=False,
            customdata=display["risk_level"].fillna("Not available").astype(str),
            hovertemplate=(
                "<b>%{y}</b><br>%{x:,.0f} forecast cases"
                "<br>Risk: %{customdata}<extra></extra>"
            ),
        )
    )
    for level_index, level in enumerate(RISK_LEVELS):
        if level not in set(data["risk_level"].dropna()):
            continue
        color = _risk_color(level)
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"color": color, "size": 9},
                name=level,
                hoverinfo="skip",
                showlegend=True,
                legendrank=level_index + 1,
            )
        )

    _base_plot_layout(fig, height=700, margin={"l": 92, "r": 52, "t": 30, "b": 62})
    fig.update_xaxes(
        title={"text": "Forecast cases", "font": {"size": 11, "color": PALETTE["muted"]}},
        rangemode="tozero",
        tickformat=",",
    )
    fig.update_yaxes(showgrid=False, tickfont={"size": 10, "color": PALETTE["ink_soft"]})
    fig.update_layout(
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.0,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 10.5, "color": PALETTE["ink_soft"]},
            "itemsizing": "constant",
            "traceorder": "normal",
        },
        bargap=0.28,
    )
    return fig


def _short_region(region: str) -> str:
    if region.startswith("REGION "):
        return "Region " + region.replace("REGION ", "", 1)
    return region


def _build_rmse_chart(models: dict) -> go.Figure:
    rows: list[tuple[str, float, str]] = []
    for name, payload in models.items():
        if not isinstance(payload, dict):
            continue
        try:
            rmse = float(payload.get("rmse"))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(rmse):
            continue
        rows.append((name, rmse, config.MODEL_LABELS.get(name, _prettify(name))))
    rows.sort(key=lambda item: item[1], reverse=True)

    colors = []
    for name, _, _ in rows:
        if name == BEST_MODEL:
            colors.append(PALETTE["teal"])
        elif name == "naive_last_week":
            colors.append("#a3b1ae")
        else:
            colors.append("#7fb3aa")

    fig = go.Figure(
        go.Bar(
            x=[value for _, value, _ in rows],
            y=[label for _, _, label in rows],
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{value:,.1f}" for _, value, _ in rows],
            textposition="outside",
            cliponaxis=False,
            textfont={"size": 10, "color": PALETTE["ink_soft"]},
            hovertemplate="<b>%{y}</b><br>RMSE %{x:,.1f} cases<extra></extra>",
            showlegend=False,
        )
    )
    _base_plot_layout(fig, height=302, margin={"l": 122, "r": 54, "t": 16, "b": 60})
    fig.update_xaxes(
        title={"text": "RMSE · cases", "font": {"size": 10.5, "color": PALETTE["muted"]}},
        rangemode="tozero",
        tickformat=",",
    )
    fig.update_yaxes(showgrid=False, tickfont={"size": 10.5, "color": PALETTE["ink_soft"]})
    return fig


def _build_test_fit_chart(predictions: pd.DataFrame, region: str, model_name: str) -> go.Figure | None:
    if predictions is None or predictions.empty or "y_true" not in predictions.columns:
        return None
    if "region" not in predictions.columns:
        return None
    subset = predictions[predictions["region"] == region].copy()
    if subset.empty:
        return None

    preferred = f"y_pred_{model_name}"
    if preferred in subset.columns:
        pred_column = preferred
    else:
        candidates = [column for column in subset.columns if column.startswith("y_pred_")]
        if not candidates:
            return None
        pred_column = candidates[0]

    subset = subset.dropna(subset=["y_true", pred_column]).sort_values("date")
    if subset.empty:
        return None

    tags = [_row_week_tag(row) for _, row in subset.iterrows()]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=subset["date"], y=subset["y_true"], mode="lines", name="Observed",
            line={"color": PALETTE["ink"], "width": 2},
            customdata=tags,
            hovertemplate="Week %{customdata}<br><b>%{y:,.0f}</b> observed<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=subset["date"], y=subset[pred_column], mode="lines", name="Predicted",
            line={"color": PALETTE["teal"], "width": 2, "dash": "dot"},
            customdata=tags,
            hovertemplate="Week %{customdata}<br><b>%{y:,.0f}</b> predicted<extra></extra>",
        )
    )
    _base_plot_layout(fig, height=276, margin={"l": 62, "r": 12, "t": 30, "b": 40})
    fig.update_xaxes(tickformat="%b %Y", nticks=6)
    fig.update_yaxes(
        title={"text": "Weekly cases", "font": {"size": 10.5, "color": PALETTE["muted"]}},
        rangemode="tozero",
        tickformat=",",
    )
    return fig


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
def _default_region() -> str:
    """Open the region carrying the largest week-1 caseload."""
    options = config.REGION_ORDER
    if forecasts is not None and not forecasts.empty:
        first = forecasts[
            (forecasts["horizon"] == min(config.HORIZONS))
            & (forecasts["region"].isin(options))
        ].copy()
        if not first.empty:
            first = first.sort_values("forecast_cases", ascending=False)
            return str(first.iloc[0]["region"])
    return options[0]


st.sidebar.markdown(
    """
    <div class="side-brand">
      <div class="mark">Philippines · DOH surveillance</div>
      <div class="name">Dengue watch</div>
      <div class="sub">Four-week regional outlooks for LGUs and community health teams.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

region_options = list(config.REGION_ORDER)
default_region = _default_region()
if default_region not in region_options:
    default_region = region_options[0]

selected_region = st.sidebar.selectbox(
    "Region",
    options=region_options,
    index=region_options.index(default_region),
    format_func=_display_label,
    key="region",
    help="17 administrative regions, shown north to south.",
)
selected_horizon = int(
    st.sidebar.slider(
        "Horizon · weeks ahead",
        min_value=min(config.HORIZONS),
        max_value=max(config.HORIZONS),
        value=min(config.HORIZONS),
        step=1,
        key="horizon",
        help="1 = next week, 4 = four weeks ahead.",
    )
)

latest_observed_label = "—"
if weekly is not None and not weekly.empty:
    latest_observed_label = _row_week_tag(weekly.sort_values("date").iloc[-1])

refresh_time = _latest_refresh(
    [config.REGIONAL_WEEKLY_CSV, config.FORECASTS_CSV, config.METRICS_JSON]
)
refresh_label = refresh_time.strftime("%d %b %Y, %H:%M") if refresh_time else "—"
model_status = BEST_LABEL or "Unavailable"

st.sidebar.markdown(
    f"""
    <div class="status-card">
      <div class="status-title">Data status</div>
      <div class="status-row"><span class="status-k">Latest observed</span>
        <span class="status-v">{html.escape(latest_observed_label)}</span></div>
      <div class="status-row"><span class="status-k">Model</span>
        <span class="status-v">{html.escape(model_status)}</span></div>
      <div class="status-row"><span class="status-k">Artifacts refreshed</span>
        <span class="status-v">{html.escape(refresh_label)}</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if forecasts is not None and not forecasts.empty:
    download_stamp = pd.to_datetime(forecasts["forecast_date"]).max()
    suffix = download_stamp.strftime("%Y%m%d") if pd.notna(download_stamp) else "latest"
    st.sidebar.download_button(
        "Download current forecasts",
        data=forecasts.to_csv(index=False).encode("utf-8"),
        file_name=f"dengue_forecasts_{suffix}.csv",
        mime="text/csv",
        width="stretch",
    )
    st.sidebar.markdown(
        '<div class="side-note">CSV covers all 17 regions and horizons 1–4.</div>',
        unsafe_allow_html=True,
    )
else:
    st.sidebar.markdown(
        '<div class="side-note">Forecast CSV is unavailable; regenerate it with '
        "<code>python3 -m src.forecast</code>.</div>",
        unsafe_allow_html=True,
    )

st.sidebar.markdown(
    '<div class="side-note">Planning signal, not a diagnosis. Verify with local '
    "surveillance and your regional health office.</div>",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Header and selected-region context
# --------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
      <div>
        <h1>Dengue outlook</h1>
        <p>Explore past cases, test a weekly upload, and see the next four weeks.</p>
      </div>
      <div class="hero-side">
        <div class="hero-meta">Latest report {html.escape(latest_observed_label)}<br>
        17 regions · weekly data</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

history = _selected_history(selected_region)
region_forecasts = _selected_forecasts(selected_region)

region_origin: pd.Timestamp | None = None
region_origin_label = "—"
if not history.empty:
    region_origin = pd.Timestamp(history["date"].iloc[-1])
    region_origin_label = _row_week_tag(history.iloc[-1])
elif not region_forecasts.empty:
    region_origin = pd.Timestamp(region_forecasts["forecast_date"].min()) - pd.Timedelta(days=7)
    region_origin_label = _week_tag(
        region_origin.isocalendar().year,
        region_origin.isocalendar().week,
        region_origin,
    )

horizon_row = None
if not region_forecasts.empty:
    match = region_forecasts[region_forecasts["horizon"] == selected_horizon]
    if not match.empty:
        horizon_row = match.iloc[0]

week1_row = None
if not region_forecasts.empty:
    match = region_forecasts[region_forecasts["horizon"] == min(config.HORIZONS)]
    if not match.empty:
        week1_row = match.iloc[0]

total_forecast = (
    float(region_forecasts["forecast_cases"].sum()) if not region_forecasts.empty else None
)

st.markdown(
    f"""
    <div class="region-head">
      <div>
        <h2>{html.escape(_display_label(selected_region))}</h2>
      </div>
      <div class="region-meta">
        Forecast origin <strong>{html.escape(region_origin_label)}</strong>
        {(" · " + html.escape(_short_date(region_origin))) if region_origin is not None else ""}
        <br>Showing horizon <strong>{selected_horizon} of {max(config.HORIZONS)}</strong>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# KPI cards
# --------------------------------------------------------------------------
latest_region = history.iloc[-1] if not history.empty else None

if latest_region is not None:
    latest_value = _fmt_int(latest_region["cases"])
    latest_sub = (
        f"{html.escape(_row_week_tag(latest_region))} · week ending "
        f"{html.escape(_short_date(latest_region['date']))}"
    )
else:
    latest_value = "—"
    latest_sub = "Observed panel unavailable"

if week1_row is not None:
    week1_value = _fmt_int(week1_row["forecast_cases"])
    week1_sub = (
        f"80% interval <strong>{_fmt_int(week1_row['lower'])}–"
        f"{_fmt_int(week1_row['upper'])}</strong> cases"
    )
else:
    week1_value = "—"
    week1_sub = "Week-1 forecast unavailable"

if total_forecast is not None and not region_forecasts.empty:
    total_value = _fmt_int(total_forecast)
    first_tag = _row_week_tag(region_forecasts.iloc[0])
    last_tag = _row_week_tag(region_forecasts.iloc[-1])
    if len(region_forecasts) == len(config.HORIZONS):
        total_sub = f"Weeks {html.escape(first_tag)} to {html.escape(last_tag)}"
    else:
        total_sub = f"{len(region_forecasts)} of {len(config.HORIZONS)} horizons available"
else:
    total_value = "—"
    total_sub = "Four-week total unavailable"

if horizon_row is not None:
    risk_level = horizon_row.get("risk_level")
    risk_value = _risk_badge(risk_level, large=True)
    risk_color = _risk_color(risk_level)
    risk_score = horizon_row.get("risk_score")
    score_text = (
        f"score {int(float(risk_score))}/4 · horizon {selected_horizon}"
        if pd.notna(risk_score)
        else f"horizon {selected_horizon} of {max(config.HORIZONS)}"
    )
    risk_sub = score_text
    risk_style = ""
else:
    risk_value = _risk_badge("Not available", large=True)
    risk_sub = "Forecast unavailable"
    risk_style = ""

if horizon_row is not None:
    change_value = _pct_html(horizon_row.get("pct_change"))
    change_sub = (
        f"Trailing 4-wk avg <strong>{_fmt_int(horizon_row.get('trailing_avg4'))}</strong>"
        f" · horizon {selected_horizon}"
    )
else:
    change_value = '<span class="pct-flat">—</span>'
    change_sub = "Comparison unavailable"

st.markdown(
    f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Latest observed</div>
        <div class="kpi-value">{latest_value}<span class="unit">cases</span></div>
        <div class="kpi-sub">{latest_sub}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Week 1 forecast</div>
        <div class="kpi-value">{week1_value}<span class="unit">cases</span></div>
        <div class="kpi-sub">{week1_sub}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Next 4 weeks</div>
        <div class="kpi-value">{total_value}<span class="unit">cases</span></div>
        <div class="kpi-sub">{total_sub}</div>
      </div>
      <div class="kpi-card" style="{risk_style}">
        <div class="kpi-label">Risk tier</div>
        <div class="kpi-value">{risk_value}</div>
        <div class="kpi-sub">{risk_sub}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Change vs 4-wk avg</div>
        <div class="kpi-value">{change_value}</div>
        <div class="kpi-sub">{change_sub}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab_region, tab_demo, tab_live, tab_national, tab_model, tab_about = st.tabs(
    [
        "Forecast",
        "Upload & predict",
        "Try values",
        "All regions",
        "Results",
        "Guide",
    ]
)

# -------------------------- Region forecast -------------------------------
with tab_region:
    forecast_error_shown = False
    st.markdown(
        f"""
        <div class="section-head">
          <div>
            <h3>Cases and forecast</h3>
            <p>History through 2024, then a four-week 2025 forecast.</p>
          </div>
          <div class="section-note">Hover for ISO week and values</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if weekly is None:
        _artifact_error(
            config.REGIONAL_WEEKLY_CSV,
            "python3 -m src.prepare",
            "Observed weekly panel",
            weekly_error,
        )
    elif forecasts is None:
        _artifact_error(
            config.FORECASTS_CSV,
            "python3 -m src.forecast",
            "Forecast artifact",
            forecasts_error,
        )
        forecast_error_shown = True
        if not history.empty:
            st.plotly_chart(
                _build_region_chart(history, pd.DataFrame(), region_origin),
                theme=None,
                config={"displayModeBar": False, "responsive": True},
                alt=(
                    f"Weekly dengue cases for {_display_label(selected_region)}; "
                    "forecast data is unavailable."
                ),
            )
            st.markdown(
                '<div class="chart-note">History only; forecast rows are missing.</div>',
                unsafe_allow_html=True,
            )
    elif history.empty:
        st.warning(
            f"No observed rows for {_display_label(selected_region)} in the weekly panel. "
            "Choose another region or regenerate the panel."
        )
    else:
        st.plotly_chart(
            _build_region_chart(history, region_forecasts, region_origin),
            theme=None,
            config={"displayModeBar": False, "responsive": True},
            alt=(
                f"Weekly dengue cases and four-week forecast for "
                f"{_display_label(selected_region)}, with an 80% interval."
            ),
        )
        st.markdown(
            '<div class="chart-note">Dotted line and band = forecast and 80% interval. '
            "Weather inputs are held at their last observed values for the four-week walk.</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="section-head" style="margin-top:4px">
          <div>
            <h3>Forecast by horizon</h3>
            <p>Each row is one week ahead of the forecast origin. The selected
            horizon is highlighted.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if forecasts is None:
        if not forecast_error_shown:
            _artifact_error(
                config.FORECASTS_CSV,
                "python3 -m src.forecast",
                "Horizon table",
                forecasts_error,
            )
    elif region_forecasts.empty:
        st.info(
            f"No forecast rows for {_display_label(selected_region)}. Regenerate "
            "`models/forecasts.csv` with `python3 -m src.forecast`."
        )
    else:
        forecast_rows = []
        for _, row in region_forecasts.iterrows():
            is_selected = int(row["horizon"]) == selected_horizon
            risk = row.get("risk_level")
            color = _risk_color(risk)
            row_style = (
                f' style="background:{_rgba(PALETTE["teal"], 0.055)}"'
                if is_selected
                else ""
            )
            first_cell_style = ""
            selected_chip = (
                ' <span class="chip">selected</span>' if is_selected else ""
            )
            forecast_rows.append(
                f"<tr{row_style}>"
                f'<td class="name nowrap"{first_cell_style}>Week {int(row["horizon"])}'
                f"{selected_chip}</td>"
                f'<td class="nowrap"><strong>{html.escape(_row_week_tag(row))}</strong>'
                f'<span class="cell-sub">{html.escape(_short_date(row["forecast_date"]))}</span></td>'
                f'<td class="num">{_fmt_int(row["forecast_cases"])}</td>'
                f'<td class="num">{_fmt_int(row["lower"])}–{_fmt_int(row["upper"])}</td>'
                f'<td class="num">{_pct_html(row.get("pct_change"))}</td>'
                f'<td class="nowrap">{_risk_chip(risk)}</td>'
                "</tr>"
            )
        st.markdown(
            '<div class="table-wrap"><table class="ph"><thead><tr>'
            "<th>Horizon</th><th>Target week</th>"
            '<th class="num">Forecast cases</th><th class="num">80% interval</th>'
            '<th class="num">vs 4-wk avg</th><th>Risk</th>'
            "</tr></thead><tbody>"
            + "".join(forecast_rows)
            + "</tbody></table></div>"
            '<div class="chart-note">80% interval = empirical residual quantiles '
            "from a rolling-origin backtest; a scaled fallback is recorded in the "
            "forecast artifact. Risk reflects growth and the seasonal baseline.</div>"
            '<div class="scroll-hint">Swipe the table sideways for the interval, '
            "change and risk columns.</div>",
            unsafe_allow_html=True,
        )

# -------------------------- Run model (live inference) --------------------
with tab_live:
    st.markdown(
        """
        <div class="section-head">
          <div>
            <h3>Try different values</h3>
            <p>Change the latest week’s values to see how the next four weeks change.</p>
          </div>
          <div class="section-note">Change values · see forecast</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    live_input_keys = {
        "cases": "live_input_cases",
        "rainfall": "live_input_rainfall",
        "temperature": "live_input_temperature",
        "humidity": "live_input_humidity",
    }
    live_result_key = "live_inference_result"
    live_region_key = "live_inference_region"

    def _reset_live_inputs() -> None:
        """Callback: clear the form so the next render uses observed values."""
        for widget_key in live_input_keys.values():
            st.session_state.pop(widget_key, None)
        st.session_state.pop(live_result_key, None)

    if weekly is None:
        _artifact_error(
            config.REGIONAL_WEEKLY_CSV,
            "python3 -m src.prepare",
            "Live inference inputs",
            weekly_error,
        )
    elif history.empty:
        st.warning(
            f"No observed rows for {_display_label(selected_region)} in the "
            "weekly panel. Choose another region or regenerate the panel."
        )
    else:
        # Changing the sidebar region resets the form to that region's latest
        # observed week and clears the previous result.
        if st.session_state.get(live_region_key) != selected_region:
            _reset_live_inputs()
            st.session_state[live_region_key] = selected_region

        latest = history.iloc[-1]
        observed_cases = float(
            min(max(_safe_float(latest.get("cases"), 0.0), 0.0), 20_000.0)
        )
        observed_rainfall = float(
            min(max(_safe_float(latest.get("rainfall"), 0.0), 0.0), 500.0)
        )
        observed_temperature = float(
            min(max(_safe_float(latest.get("temperature"), 25.0), 15.0), 40.0)
        )
        observed_humidity = float(
            min(max(_safe_float(latest.get("humidity"), 18.0), 0.0), 40.0)
        )
        # Values shown in the form. Widgets round weather to two decimals, so
        # only fields that differ from these defaults are sent as overrides.
        input_defaults = {
            "cases": float(int(round(observed_cases))),
            "rainfall": round(observed_rainfall, 2),
            "temperature": round(observed_temperature, 2),
            "humidity": round(observed_humidity, 2),
        }
        latest_label = html.escape(_row_week_tag(latest))

        with st.form("live_inference_form"):
            cases_column, weather_column = st.columns(2, gap="large")
            with cases_column:
                live_cases = st.number_input(
                    "Reported cases · latest observed week",
                    min_value=0,
                    max_value=20_000,
                    value=int(input_defaults["cases"]),
                    step=1,
                    key=live_input_keys["cases"],
                    help=(
                        f"DOH weekly case count for {latest_label}. "
                        "Enter a whole number from 0 to 20,000."
                    ),
                )
                live_temperature = st.number_input(
                    "Mean temperature · °C",
                    min_value=15.0,
                    max_value=40.0,
                    value=input_defaults["temperature"],
                    step=0.01,
                    format="%.2f",
                    key=live_input_keys["temperature"],
                    help=(
                        "Weekly mean 2 m air temperature in degrees Celsius. "
                        "Range 15-40 °C."
                    ),
                )
            with weather_column:
                live_rainfall = st.number_input(
                    "Rainfall · mm",
                    min_value=0.0,
                    max_value=500.0,
                    value=input_defaults["rainfall"],
                    step=0.01,
                    format="%.2f",
                    key=live_input_keys["rainfall"],
                    help="Weekly rainfall in millimetres. Range 0-500 mm.",
                )
                live_humidity = st.number_input(
                    "Specific humidity · g/kg",
                    min_value=0.0,
                    max_value=40.0,
                    value=input_defaults["humidity"],
                    step=0.01,
                    format="%.2f",
                    key=live_input_keys["humidity"],
                    help=(
                        "Weekly mean specific humidity in grams per kilogram. "
                        "Range 0-40 g/kg."
                    ),
                )

            submit_column, reset_column, spacer = st.columns([1, 1.2, 2])
            with submit_column:
                submitted = st.form_submit_button(
                    "Predict", type="primary", width="stretch"
                )
            with reset_column:
                st.form_submit_button(
                    "Reset to observed values",
                    on_click=_reset_live_inputs,
                    width="stretch",
                )

            if submitted:
                inputs = {
                    "cases": float(live_cases),
                    "rainfall": float(live_rainfall),
                    "temperature": float(live_temperature),
                    "humidity": float(live_humidity),
                }
                overrides = {
                    key: value
                    for key, value in inputs.items()
                    if abs(value - input_defaults[key]) > 1e-9
                }
                try:
                    with st.spinner("Running the trained model…"):
                        live_output = forecast_live(
                            selected_region,
                            overrides=overrides or None,
                            as_of=config.DEMO_CUTOFF,
                        )
                except ValueError as exc:
                    st.session_state.pop(live_result_key, None)
                    st.error(str(exc))
                except Exception as exc:  # noqa: BLE001 - never a traceback in the UI
                    st.session_state.pop(live_result_key, None)
                    st.error(
                        "Live inference failed unexpectedly "
                        f"({type(exc).__name__}). Check that the model artifacts "
                        "exist, then try again."
                    )
                else:
                    st.session_state[live_result_key] = {
                        "region": selected_region,
                        "result": live_output,
                        "inputs": inputs,
                    }

        stored = st.session_state.get(live_result_key)
        if not isinstance(stored, dict) or stored.get("region") != selected_region:
            st.info("Change this week's inputs, then run the model.")
        else:
            result = stored["result"]
            live_frame = result["frame"]
            latency_ms = float(result["latency_ms"])
            applied = result["overrides"]

            st.markdown(
                f'<div class="chart-note" style="font-size:0.86rem">'
                f'<span class="chip">Live inference</span> · '
                f"<code>best_model.joblib</code> · "
                f"{html.escape(str(result['model_name']))} · "
                f"{latency_ms:.1f} ms</div>",
                unsafe_allow_html=True,
            )

            chart_history = history.copy()
            override_cases = applied.get("cases")
            if (
                override_cases is not None
                and abs(float(override_cases) - float(chart_history["cases"].iloc[-1]))
                > 1e-9
            ):
                chart_history.loc[chart_history.index[-1], "cases"] = float(
                    override_cases
                )

            st.plotly_chart(
                _build_region_chart(
                    chart_history,
                    live_frame,
                    pd.Timestamp(result["origin"]),
                ),
                theme=None,
                config={"displayModeBar": False, "responsive": True},
                alt=(
                    f"Live four-week dengue forecast for "
                    f"{_display_label(selected_region)} from the what-if inputs, "
                    "with an 80% interval."
                ),
            )
            st.markdown(
                '<div class="chart-note">The observed line ends at your case '
                "input for the latest week when it differs from the report; the "
                "dotted line and band are the live forecast and 80% interval.</div>",
                unsafe_allow_html=True,
            )

            saved_lookup: dict[int, pd.Series] = {}
            if region_forecasts is not None and not region_forecasts.empty:
                for _, saved_row in region_forecasts.iterrows():
                    saved_lookup[int(saved_row["horizon"])] = saved_row

            live_rows = []
            for _, row in live_frame.sort_values("horizon").iterrows():
                horizon = int(row["horizon"])
                saved_row = saved_lookup.get(horizon)
                if saved_row is None:
                    saved_text = "—"
                    delta_text = "—"
                else:
                    saved_text = _fmt_int(saved_row["forecast_cases"])
                    delta = float(row["forecast_cases"]) - float(
                        saved_row["forecast_cases"]
                    )
                    delta_text = f"{delta:+,.1f}"
                live_rows.append(
                    "<tr>"
                    f'<td class="name nowrap">Week {horizon}</td>'
                    f'<td class="nowrap"><strong>{html.escape(_row_week_tag(row))}</strong>'
                    f'<span class="cell-sub">'
                    f'{html.escape(_short_date(row["forecast_date"]))}</span></td>'
                    f'<td class="num"><strong>{_fmt_int(row["forecast_cases"])}</strong></td>'
                    f'<td class="num">{_fmt_int(row["lower"])}–{_fmt_int(row["upper"])}</td>'
                    f'<td class="num">{_pct_html(row.get("pct_change"))}</td>'
                    f'<td class="nowrap">{_risk_chip(row.get("risk_level"))}</td>'
                    f'<td class="num">{saved_text}</td>'
                    f'<td class="num">{delta_text}</td>'
                    "</tr>"
                )

            st.markdown(
                '<div class="table-wrap"><table class="ph"><thead><tr>'
                "<th>Horizon</th><th>Target week</th>"
                '<th class="num">Live forecast</th><th class="num">80% interval</th>'
                '<th class="num">vs 4-wk avg</th><th>Risk</th>'
                '<th class="num">Saved outlook</th><th class="num">Δ live − saved</th>'
                "</tr></thead><tbody>"
                + "".join(live_rows)
                + "</tbody></table></div>"
                '<div class="chart-note">Live values are produced now by '
                f"<code>{html.escape(str(result['model_name']))}</code> from the "
                "four inputs above. The saved outlook is the precomputed "
                "<code>models/forecasts.csv</code>; a zero delta means the inputs "
                "match the observed week.</div>"
                '<div class="scroll-hint">Swipe the table sideways for the interval, '
                "risk and comparison columns.</div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div class="chart-note">Forecast origin '
                f"<strong>{html.escape(str(result['origin']))}</strong> · inputs "
                f"{_fmt_int(stored['inputs']['cases'])} cases, "
                f"{_fmt_float(stored['inputs']['rainfall'], 2)} mm, "
                f"{_fmt_float(stored['inputs']['temperature'], 2)} °C, "
                f"{_fmt_float(stored['inputs']['humidity'], 2)} g/kg · "
                f"model {html.escape(str(result['model_name']))} · "
                f"{latency_ms:.1f} ms.</div>",
                unsafe_allow_html=True,
            )

# -------------------------- National overview ----------------------------
with tab_national:
    st.markdown(
        f"""
        <div class="section-head">
          <div>
            <h3>All regions · week {selected_horizon}</h3>
            <p>Compare the forecast and risk level across all 17 regions.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if forecasts is None:
        _artifact_error(
            config.FORECASTS_CSV,
            "python3 -m src.forecast",
            "National comparison",
            forecasts_error,
        )
    else:
        national = _national_frame(selected_horizon)
        if national.empty:
            st.info(
                f"No forecasts for horizon {selected_horizon}. Regenerate "
                "`models/forecasts.csv` with `python3 -m src.forecast`."
            )
        else:
            if len(national) < len(config.REGION_ORDER):
                st.warning(
                    f"Only {len(national)} of {len(config.REGION_ORDER)} regions "
                    f"have forecast rows for horizon {selected_horizon}. Regenerate "
                    "`models/forecasts.csv` with `python3 -m src.forecast`."
                )
            table_column, chart_column = st.columns([1.55, 1], gap="large")
            with table_column:
                national_rows = []
                for _, row in national.iterrows():
                    risk = row.get("risk_level")
                    color = _risk_color(risk)
                    national_rows.append(
                        f'<tr style="background:{_rgba(color, 0.045)}">'
                        f'<td class="name">'
                        f"{html.escape(_display_label(str(row['region'])))}</td>"
                        f'<td class="num"><strong>{_fmt_int(row["forecast_cases"])}</strong></td>'
                        f'<td class="num">{_pct_html(row.get("pct_change"))}</td>'
                        f'<td class="nowrap">{_risk_chip(risk)}</td>'
                        "</tr>"
                    )
                st.markdown(
                    '<div class="table-wrap"><table class="ph">'
                    "<thead><tr><th>Region</th>"
                    '<th class="num">Forecast cases</th>'
                    '<th class="num">vs 4-wk avg</th><th>Risk</th></tr></thead><tbody>'
                    + "".join(national_rows)
                    + "</tbody></table></div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="chart-note">Row tint and left rule encode the risk '
                    "tier. Percentages compare the forecast with the region's trailing "
                    "four-week average.</div>",
                    unsafe_allow_html=True,
                )
            with chart_column:
                st.plotly_chart(
                    _build_national_chart(national),
                    theme=None,
                    config={"displayModeBar": False, "responsive": True},
                    alt=(
                        f"Forecast dengue cases for {len(national)} regions at "
                        f"horizon {selected_horizon}, colored by risk tier."
                    ),
                )
                national_total = float(national["forecast_cases"].sum())
                elevated = int(
                    national["risk_level"].isin(["High", "Very High"]).sum()
                )
                st.markdown(
                    f'<div class="chart-note">National total: '
                    f"<strong>{_fmt_int(national_total)} forecast cases</strong> across "
                    f"{len(national)} regions. <strong>{elevated}</strong> "
                    f"{'region is' if elevated == 1 else 'regions are'} at High or "
                    "Very High risk. Bars show whole cases.</div>",
                    unsafe_allow_html=True,
                )

# -------------------------- Historical validation demo -------------------
with tab_demo:
    split = metrics.get("split") if metrics else {}
    train_end = str(split.get("train_end", ""))
    cutoff_year = int(train_end[:4]) if train_end[:4].isdigit() else 2024

    st.markdown(
        f"""
        <div class="section-head">
          <div>
            <h3>Upload weekly data</h3>
            <p>The model learns from records through <strong>{cutoff_year}</strong>.
            Upload the next weekly record, then see its forecast.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if test_predictions is None or test_predictions.empty:
        st.info(
            "Historical prediction records are unavailable. Regenerate them with "
            "`python -m src.train`."
        )
    else:
        available_years = sorted(
            int(year) for year in test_predictions["date"].dt.year.dropna().unique()
        )
        available_models = [
            name for name in [*config.MODEL_NAMES, "naive_last_week"]
            if f"y_pred_{name}" in test_predictions.columns
        ]
        if not available_years or not available_models:
            st.info("No usable historical prediction series are available.")
        else:
            control_a, control_b, control_c = st.columns(3, gap="medium")
            with control_a:
                st.selectbox(
                    "Training data through",
                    [cutoff_year],
                    key="demo_cutoff_year",
                    help="Fixed to protect the 2025 records from training-data leakage.",
                )
            with control_b:
                demo_year = st.selectbox(
                    "Compare with actual year",
                    available_years,
                    key="demo_actual_year",
                )
            with control_c:
                demo_model = st.selectbox(
                    "Model",
                    available_models,
                    index=available_models.index(BEST_MODEL)
                    if BEST_MODEL in available_models else 0,
                    format_func=lambda name: config.MODEL_LABELS.get(name, _prettify(name)),
                    key="demo_model",
                )

            demo_region = st.selectbox(
                "Region",
                region_options,
                index=region_options.index(selected_region),
                format_func=_display_label,
                key="demo_region",
            )
            st.markdown(
                '<div class="section-head" style="margin-top:18px"><div>'
                "<h3>Upload a new weekly observation</h3>"
                "<p>Upload CSV or Excel rows for the selected region. The rows are "
                "validated and used only for this forecast; they never overwrite the "
                "training dataset.</p></div></div>",
                unsafe_allow_html=True,
            )
            expected_upload_date = (
                pd.Timestamp(train_end) + pd.Timedelta(days=7)
            ).date().isoformat() if train_end else "the next Monday"
            st.caption(
                "Required columns: " + ", ".join(UPLOAD_REQUIRED_COLUMNS) + ". "
                f"For this demo, upload one region at a time, beginning {expected_upload_date}, "
                "with consecutive Monday dates."
            )
            template_csv = pd.DataFrame(columns=UPLOAD_REQUIRED_COLUMNS).to_csv(index=False)
            st.download_button(
                "Download CSV template",
                data=template_csv,
                file_name="weekly_dengue_upload_template.csv",
                mime="text/csv",
                key="demo_upload_template",
            )
            upload = st.file_uploader(
                "Weekly data file",
                type=["csv", "xlsx", "xls"],
                key="demo_weekly_upload",
                help="CSV and Excel files are accepted. The uploaded data stays in memory for this browser session only.",
            )
            upload_result_key = "demo_uploaded_forecast"
            if upload is not None:
                try:
                    if upload.name.lower().endswith(".csv"):
                        uploaded_frame = pd.read_csv(upload)
                    else:
                        uploaded_frame = pd.read_excel(upload)
                except Exception as exc:  # noqa: BLE001 - user-facing file error
                    uploaded_frame = None
                    st.error(
                        "The file could not be read. Upload a valid CSV or Excel workbook "
                        f"with one data sheet ({type(exc).__name__})."
                    )
                if uploaded_frame is not None:
                    st.caption(
                        f"Read {len(uploaded_frame):,} row(s) and "
                        f"{len(uploaded_frame.columns):,} column(s)."
                    )
                    if st.button("Predict from upload", type="primary", key="demo_upload_run"):
                        try:
                            clean_upload = validate_uploaded_weekly(
                                uploaded_frame, demo_region, train_end
                            )
                            with st.spinner("Validating uploaded weeks and running the trained model…"):
                                upload_result = forecast_live(
                                    demo_region,
                                    as_of=train_end,
                                    uploaded_weekly=clean_upload,
                                )
                        except ValueError as exc:
                            st.session_state.pop(upload_result_key, None)
                            st.error(str(exc))
                        except Exception as exc:  # noqa: BLE001 - keep implementation details out of UI
                            st.session_state.pop(upload_result_key, None)
                            st.error(
                                "The uploaded data could not be forecast "
                                f"({type(exc).__name__}). Check the required columns and try again."
                            )
                        else:
                            st.session_state[upload_result_key] = {
                                "region": demo_region,
                                "source": upload.name,
                                "rows": len(clean_upload),
                                "result": upload_result,
                            }
            uploaded_result = st.session_state.get(upload_result_key)
            if isinstance(uploaded_result, dict) and uploaded_result.get("region") == demo_region:
                uploaded_frame = uploaded_result["result"]
                st.success(
                    f"Accepted {uploaded_result['rows']} uploaded week(s) from "
                    f"{uploaded_result['source']}. Forecast origin: {uploaded_frame['origin']}."
                )
                upload_rows = "".join(
                    "<tr>"
                    f'<td class="num">{int(row.horizon)}</td>'
                    f"<td>{html.escape(str(row.forecast_date))}</td>"
                    f'<td class="num"><strong>{_fmt_int(row.forecast_cases)}</strong></td>'
                    f'<td class="num">{_fmt_int(row.lower)}</td>'
                    f'<td class="num">{_fmt_int(row.upper)}</td>'
                    f"<td>{_risk_chip(row.risk_level)}</td>"
                    "</tr>"
                    for row in uploaded_frame["frame"].itertuples(index=False)
                )
                st.markdown(
                    '<div class="table-wrap"><table class="ph"><thead><tr>'
                    '<th class="num">Weeks ahead</th><th>Forecast week</th>'
                    '<th class="num">Predicted cases</th><th class="num">Lower</th>'
                    '<th class="num">Upper</th><th>Risk</th></tr></thead><tbody>'
                    + upload_rows + "</tbody></table></div>",
                    unsafe_allow_html=True,
                )
            demo_rows = test_predictions[
                (test_predictions["region"] == demo_region)
                & (test_predictions["date"].dt.year == demo_year)
            ].copy()
            prediction_column = f"y_pred_{demo_model}"
            demo_rows = demo_rows.dropna(subset=["y_true", prediction_column]).sort_values("date")

            if demo_rows.empty:
                st.info("No saved predictions match that region and year.")
            else:
                actual = pd.to_numeric(demo_rows["y_true"], errors="coerce").to_numpy(dtype=float)
                predicted = pd.to_numeric(demo_rows[prediction_column], errors="coerce").to_numpy(dtype=float)
                errors = actual - predicted
                mae = float(np.mean(np.abs(errors)))
                rmse = float(np.sqrt(np.mean(errors ** 2)))
                _summary_band(
                    [
                        ("Training cutoff", str(cutoff_year), False),
                        ("Actual comparison", str(demo_year), False),
                        ("Selected-region MAE", f"{mae:,.1f} cases", False),
                        ("Selected-region RMSE", f"{rmse:,.1f} cases", False),
                    ]
                )
                st.plotly_chart(
                    _build_test_fit_chart(demo_rows, demo_region, demo_model),
                    theme=None,
                    config={"displayModeBar": False, "responsive": True},
                    alt=(
                        f"Actual and predicted weekly dengue cases in "
                        f"{_display_label(demo_region)} during {demo_year}."
                    ),
                )
                table = demo_rows[["date", "y_true", prediction_column]].copy()
                table["Absolute error"] = np.abs(errors).round(1)
                table = table.rename(columns={
                    "date": "Week",
                    "y_true": "Actual cases",
                    prediction_column: "Predicted cases",
                })
                comparison_rows = "".join(
                    "<tr>"
                    f"<td>{pd.Timestamp(date).date().isoformat()}</td>"
                    f'<td class="num">{_fmt_int(observed)}</td>'
                    f'<td class="num">{_fmt_int(estimate)}</td>'
                    f'<td class="num">{_fmt_float(absolute_error, 1)}</td>'
                    "</tr>"
                    for date, observed, estimate, absolute_error in zip(
                        demo_rows["date"], actual, predicted, np.abs(errors)
                    )
                )
                st.markdown(
                    '<div class="table-wrap"><table class="ph"><thead><tr>'
                    "<th>Week</th><th class=\"num\">Actual cases</th>"
                    "<th class=\"num\">Predicted cases</th><th class=\"num\">Absolute error</th>"
                    "</tr></thead><tbody>" + comparison_rows + "</tbody></table></div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="chart-note">This is a historical backtest, not a '
                    'future claim: 2025 cases are shown only after the model has made '
                    'its held-out predictions. Change the region or model to continue '
                    'the demonstration.</div>',
                    unsafe_allow_html=True,
                )

# -------------------------- Model performance ----------------------------
with tab_model:
    feature_count = metrics.get("feature_count") if metrics else None
    try:
        matrix_text = f"{int(feature_count)}-feature matrix"
    except (TypeError, ValueError):
        matrix_text = "feature matrix"
    st.markdown(
        f"""
        <div class="section-head">
          <div>
            <h3>How accurate was it?</h3>
            <p>Compare the forecast with the real 2025 case counts.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if metrics is None:
        _artifact_error(
            config.METRICS_JSON,
            "python3 -m src.train",
            "Model metrics",
            metrics_error,
        )
    else:
        models = metrics.get("models") or {}
        split = metrics.get("split") or {}
        dataset = metrics.get("dataset") or {}
        best_rmse = None
        best_payload = models.get(BEST_MODEL) if isinstance(models, dict) else None
        if isinstance(best_payload, dict):
            try:
                best_rmse = float(best_payload.get("rmse"))
            except (TypeError, ValueError):
                best_rmse = None

        reduction = metrics.get("naive_rmse_reduction_pct")
        try:
            reduction_number = float(reduction)
        except (TypeError, ValueError):
            reduction_number = None
        reduction_html = (
            f'<span style="color:{PALETTE["green_ink"]}">'
            f"{reduction_number:.1f}% lower</span>"
            if reduction_number is not None and np.isfinite(reduction_number)
            else "—"
        )
        split_start = split.get("test_start", config.TEST_START)
        split_end = split.get("test_end", "—")
        _summary_band(
            [
                ("Selected model", html.escape(BEST_LABEL or "—"), False),
                ("Hold-out RMSE", f"{best_rmse:,.1f} cases" if best_rmse is not None else "—", False),
                ("RMSE vs naive", reduction_html, False),
                (
                    "Test window",
                    f"{html.escape(str(split_start))} to {html.escape(str(split_end))}",
                    True,
                ),
            ]
        )

        ordered_names: list[str] = []
        for name in list(config.MODEL_NAMES) + ["naive_last_week"]:
            if name in models and name not in ordered_names:
                ordered_names.append(name)
        for name in models:
            if name not in ordered_names:
                ordered_names.append(str(name))
        ordered_names.sort(
            key=lambda name: _safe_float(
                models[name].get("rmse")
                if isinstance(models.get(name), dict)
                else None
            )
        )

        metric_rows = []
        for name in ordered_names:
            payload = models.get(name)
            if not isinstance(payload, dict):
                continue
            is_best = name == BEST_MODEL
            is_naive = name == "naive_last_week"
            label = config.MODEL_LABELS.get(name, _prettify(name))
            chips = ""
            if is_best:
                chips += ' <span class="chip">selected</span>'
            if is_naive:
                chips += ' <span class="chip gray">baseline</span>'
            row_style = (
                f' style="background:{_rgba(PALETTE["teal"], 0.055)}"'
                if is_best
                else ""
            )
            first_style = ""
            metric_rows.append(
                f"<tr{row_style}>"
                f'<td class="name"{first_style}>{html.escape(label)}{chips}</td>'
                f'<td class="num">{_fmt_float(payload.get("mae"), 1)}</td>'
                f'<td class="num">{_fmt_float(payload.get("rmse"), 1)}</td>'
                f'<td class="num">{_fmt_float(payload.get("r2"), 3)}</td>'
                f'<td class="num">{_fmt_float(payload.get("smape"), 1, "%")}</td>'
                f'<td class="num">{_fmt_float(payload.get("mape"), 1, "%")}</td>'
                f'<td class="num">{_fmt_int(payload.get("n_test"))}</td>'
                "</tr>"
            )
        st.markdown(
            '<div class="table-wrap"><table class="ph"><thead><tr>'
            "<th>Model</th><th class=\"num\">MAE</th><th class=\"num\">RMSE</th>"
            "<th class=\"num\">R²</th><th class=\"num\">sMAPE</th>"
            "<th class=\"num\">MAPE</th><th class=\"num\">Test rows</th>"
            "</tr></thead><tbody>"
            + "".join(metric_rows)
            + "</tbody></table></div>"
            '<div class="chart-note">Lower MAE, RMSE, sMAPE and MAPE are better; '
            "higher R² is better. MAPE excludes zero-case weeks. Metrics are loaded "
            "from `models/metrics.json`.</div>"
            '<div class="scroll-hint">Swipe sideways to see every metric and the '
            "test-row count.</div>",
            unsafe_allow_html=True,
        )

        left, right = st.columns([1, 1.05], gap="large")
        with left:
            st.markdown(
                '<div class="section-head" style="margin-top:16px"><div>'
                "<h3>RMSE by model</h3>"
                "<p>Error in weekly cases on the same hold-out observations.</p>"
                "</div></div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                _build_rmse_chart(models),
                theme=None,
                config={"displayModeBar": False, "responsive": True},
                alt="Root mean squared error on the hold-out period, by model.",
            )

            st.markdown(
                '<div class="section-head" style="margin-top:16px"><div>'
                f"<h3>Observed vs predicted · {html.escape(_display_label(selected_region))}</h3>"
                "<p>Hold-out period, selected region.</p></div></div>",
                unsafe_allow_html=True,
            )
            if test_predictions is None:
                st.markdown(
                    '<div class="chart-note">Test-prediction series unavailable. '
                    "Regenerate with <code>python3 -m src.train</code>.</div>",
                    unsafe_allow_html=True,
                )
            else:
                fit_figure = _build_test_fit_chart(test_predictions, selected_region, BEST_MODEL)
                if fit_figure is None:
                    st.markdown(
                        '<div class="chart-note">No usable prediction columns for this '
                        "region in `models/test_predictions.csv`.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.plotly_chart(
                        fit_figure,
                        theme=None,
                        config={"displayModeBar": False, "responsive": True},
                        alt=(
                            f"Observed and predicted weekly dengue cases for "
                            f"{_display_label(selected_region)} during the hold-out "
                            "period."
                        ),
                    )

        with right:
            st.markdown(
                '<div class="section-head" style="margin-top:16px"><div>'
                "<h3>Per-region error</h3>"
                "<p>Selected model, ranked by RMSE. Darker cells mark larger error.</p>"
                "</div></div>",
                unsafe_allow_html=True,
            )
            per_region = metrics.get("per_region") or {}
            per_region_model = BEST_MODEL
            if not isinstance(per_region, dict) or per_region_model not in per_region:
                candidates = [
                    name for name in (per_region or {})
                    if isinstance(per_region.get(name), dict) and per_region.get(name)
                ]
                per_region_model = candidates[0] if candidates else None
            region_payload = (
                per_region.get(per_region_model) if per_region_model else None
            )
            if not isinstance(region_payload, dict) or not region_payload:
                st.info(
                    "Per-region metrics are not available in `models/metrics.json`. "
                    "Regenerate with `python3 -m src.train`."
                )
            else:
                region_rows = []
                for region in config.REGION_ORDER:
                    payload = region_payload.get(region)
                    if isinstance(payload, dict):
                        region_rows.append((region, payload))
                for region, payload in region_payload.items():
                    if region not in config.REGION_ORDER and isinstance(payload, dict):
                        region_rows.append((region, payload))
                rmse_values = []
                for _, payload in region_rows:
                    try:
                        value = float(payload.get("rmse"))
                    except (TypeError, ValueError):
                        value = None
                    rmse_values.append(value if value is not None and np.isfinite(value) else 0.0)
                max_rmse = max(rmse_values) if rmse_values else 0.0
                region_rows.sort(
                    key=lambda item: _safe_float(
                        item[1].get("rmse"), default=float("-inf")
                    ),
                    reverse=True,
                )
                error_rows = []
                for region, payload in region_rows:
                    try:
                        rmse_value = float(payload.get("rmse"))
                    except (TypeError, ValueError):
                        rmse_value = 0.0
                    alpha = 0.045 + 0.26 * (rmse_value / max_rmse) if max_rmse > 0 else 0.045
                    error_rows.append(
                        "<tr>"
                        f'<td class="name">{html.escape(_display_label(region))}</td>'
                        f'<td class="num">{_fmt_float(payload.get("mae"), 1)}</td>'
                        f'<td class="num" style="background:{_rgba("#c62828", alpha)}">'
                        f'{_fmt_float(payload.get("rmse"), 1)}</td>'
                        f'<td class="num">{_fmt_float(payload.get("r2"), 3)}</td>'
                        f'<td class="num">{_fmt_float(payload.get("smape"), 1, "%")}</td>'
                        "</tr>"
                    )
                model_note = config.MODEL_LABELS.get(
                    per_region_model or "", _prettify(per_region_model)
                )
                st.markdown(
                    '<div class="table-wrap"><div class="table-scroll"><table class="ph">'
                    "<thead><tr><th>Region</th><th class=\"num\">MAE</th>"
                    "<th class=\"num\">RMSE</th><th class=\"num\">R²</th>"
                    "<th class=\"num\">sMAPE</th></tr></thead><tbody>"
                    + "".join(error_rows)
                    + "</tbody></table></div></div>"
                    f'<div class="chart-note">Errors for {html.escape(model_note)}. '
                    "Small regions have small absolute errors; compare sMAPE alongside "
                    "RMSE.</div>",
                    unsafe_allow_html=True,
                )

# -------------------------- About & methods ------------------------------
with tab_about:
    dataset = metrics.get("dataset", {}) if metrics else {}
    split = metrics.get("split", {}) if metrics else {}
    if weekly is not None and not weekly.empty:
        panel_start = _short_date(weekly["date"].min())
        panel_end = _short_date(weekly["date"].max())
        panel_rows = f"{len(weekly):,}"
        panel_regions = f"{weekly['region'].nunique()}"
    else:
        panel_start = _short_date(dataset.get("start"))
        panel_end = _short_date(dataset.get("end"))
        panel_rows = _fmt_int(dataset.get("rows"))
        panel_regions = _fmt_int(dataset.get("regions"))

    feature_count = metrics.get("feature_count") if metrics else None
    feature_text = (
        f"{int(feature_count)} engineered features" if feature_count is not None
        else "engineered lag, rolling, seasonal, weather and region features"
    )
    test_start = split.get("test_start", config.TEST_START)
    test_end = split.get("test_end", "—")
    train_end = split.get("train_end", "—")
    test_rows_text = _fmt_int(split.get("test_rows")) if split else "—"
    best_text = BEST_LABEL or "the selected model"
    val_year = str(config.VAL_START)[:4]
    growth_mod = f"{config.GROWTH_MODERATE * 100:.0f}%"
    growth_high = f"{config.GROWTH_HIGH * 100:.0f}%"
    level_mod = f"{config.LEVEL_MODERATE:.2f}×"
    level_high = f"{config.LEVEL_HIGH:.2f}×"

    risk_rows = []
    for low, high, label in config.RISK_TIERS:
        score_label = str(low) if low == high else f"{low}–{high}"
        risk_rows.append(
            f"<tr><td>Score {score_label}</td><td>{_risk_chip(label)}</td></tr>"
        )

    st.markdown(
        f"""
        <div class="method-grid">
          <div class="method-card">
            <div class="kicker">Data</div>
            <h4>What the panel contains</h4>
            <p>Weekly dengue case counts from the Philippine Department of Health
            (DOH) Epidemiology Bureau, published in the Dengue Environmental Vars
            dataset (<a href="https://doi.org/10.5281/zenodo.21978184"
            target="_blank" rel="noopener">Zenodo DOI 10.5281/zenodo.21978184</a>,
            “Regional Data” sheet). Rainfall comes from HDX; temperature and
            specific humidity from ERA5-Land.</p>
            <p><strong>{html.escape(panel_rows)} region-weeks</strong> ·
            {html.escape(panel_regions)} regions · {html.escape(panel_start)} to
            {html.escape(panel_end)}. The publisher excludes 2020–2021, so the
            series is treated as two continuous segments and lags never cross the
            gap.</p>
          </div>
          <div class="method-card">
            <div class="kicker">Model and validation</div>
            <h4>Strictly temporal evaluation</h4>
            <p>The system learns from earlier weekly patterns in cases, weather,
            seasons and regions. It learns only from records through 2024, then
            checks its 2025 forecasts against real 2025 case counts it did not
            see during training. <strong>{html.escape(best_text)}</strong> gave
            the best result for this comparison across 17 regions.</p>
          </div>
          <div class="method-card">
            <div class="kicker">Forecast generation</div>
            <h4>Four recursive weekly steps</h4>
            <p>Each predicted week is appended to the region’s history and used as
            a lag when predicting the next week. Because future weather is unknown,
            rainfall, temperature and specific humidity are held at their last
            observed values for all four steps. That is a documented persistence
            assumption, not a weather forecast.</p>
            <p>The forecast includes a likely range, because real case counts can
            be higher or lower than the estimate. Risk is recalculated each week.</p>
          </div>
          <div class="method-card">
            <div class="kicker">Risk tiers</div>
            <h4>Growth and seasonal level</h4>
            <p>The 0–4 score adds points for growth versus the trailing four-week
            average and for level versus the region’s seasonal baseline: median
            cases for the same ISO week in prior seasons, falling back to the
            all-history median when fewer than three prior seasons exist.</p>
            <table class="risk-key">{"".join(risk_rows)}</table>
            <p>Growth: +2 at ≥{growth_high}, +1 at ≥{growth_mod}<br>
            Level: +2 at ≥{level_high} the seasonal baseline, +1 at ≥{level_mod}.</p>
          </div>
          <div class="method-card ethics wide">
            <div class="kicker">Limitations and ethical use</div>
            <h4>An early-warning signal, not a diagnosis</h4>
            <ul>
              <li>This tool does not predict individual cases and must not be used
              to diagnose, triage or stigmatise people or places.</li>
              <li>Surveillance data are subject to reporting delay, under-reporting
              and revision. Forecasts inherit those limits, and intervals may be
              too narrow during outbreaks or data disruptions.</li>
              <li>Holding weather constant can miss conditions that change
              transmission. Local surveillance, case audits, vector-control
              knowledge and clinical judgement should override the model when they
              conflict.</li>
              <li>Use the outlook to start planning conversations — clinic capacity,
              community vector control, risk communication — not as the sole basis
              for automatic resource decisions, travel restrictions or blame.</li>
              <li>Confirm signals with your regional DOH office and local
              epidemiology and surveillance unit before public action.</li>
            </ul>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="app-footer">
      <strong>Philippine dengue early warning.</strong> A planning aid for LGUs
      and community health teams. Forecasts are probabilistic and should be read
      with local surveillance. Data: DOH Epidemiology Bureau, HDX rainfall,
      ERA5-Land. Artifacts refreshed {html.escape(refresh_label)}.
    </div>
    """,
    unsafe_allow_html=True,
)
