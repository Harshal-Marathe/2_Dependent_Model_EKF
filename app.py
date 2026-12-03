"""
RBE MMM Platform · Rainbrain 2 v8 — Main entry point.

Run with:  streamlit run app.py

This file only wires the page together: page config, global styles,
session-state init, sidebar, and the six tabs. All business logic lives
under modules/.
"""

import streamlit as st

from modules.dependencies import PROPHET_AVAILABLE, HOLIDAYS_AVAILABLE, NEVERGRAD_AVAILABLE
from modules.styles import apply_styles
from modules.state import init_session_state
from modules.sidebar import render_sidebar

from modules.tabs.tab1_data_upload import render_tab1
from modules.tabs.tab2_prophet import render_tab2
from modules.tabs.tab_eda import render_tab_eda
from modules.tabs.tab3_correlation import render_tab3
from modules.tabs.tab4_configuration import render_tab4
from modules.tabs.tab5_run_model import render_tab5
from modules.tabs.tab6_results import render_tab6
from modules.tabs.tab7_refine import render_tab7


# ════════════════════════════════════════════════════════════════════
# PAGE CONFIG  (must be the first Streamlit call)
# ════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="2 Dependent Model", page_icon="📡",
                   layout="wide", initial_sidebar_state="expanded")

apply_styles()
init_session_state()
render_sidebar(NEVERGRAD_AVAILABLE)


# ════════════════════════════════════════════════════════════════════
# TABS — a four-step view by default; the switch in the sidebar shows
# the full expert set (Prophet, EDA, correlation, refine).
# ════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.divider()
    st.toggle("Show advanced tabs", key="show_advanced",
              help="Adds Prophet decomposition, EDA, correlation and the refine tab.")

SIMPLE_TABS = [
    ("1 · Data",    render_tab1),
    ("2 · Setup",   render_tab4),
    ("3 · Run",     lambda: render_tab5(NEVERGRAD_AVAILABLE)),
    ("4 · Results", render_tab6),
]
ADVANCED_TABS = [
    ("1 · Data Upload",         render_tab1),
    ("2 · Prophet Decomp",      lambda: render_tab2(PROPHET_AVAILABLE, HOLIDAYS_AVAILABLE)),
    ("3 · EDA",                 render_tab_eda),
    ("4 · Correlation & Synergy", render_tab3),
    ("5 · Configuration",       render_tab4),
    ("6 · Run Model",           lambda: render_tab5(NEVERGRAD_AVAILABLE)),
    ("7 · Results & ROI",       render_tab6),
    ("8 · Refine & Refit",      render_tab7),
]

if st.session_state.get("show_advanced", False):
    active = ADVANCED_TABS
else:
    active = SIMPLE_TABS
    st.caption("Four steps: load your data, set up the model, run it, then read the results. "
               "Turn on **Show advanced tabs** in the sidebar for the expert tools.")

for tab, (_, render) in zip(st.tabs([label for label, _ in active]), active):
    with tab:
        render()
