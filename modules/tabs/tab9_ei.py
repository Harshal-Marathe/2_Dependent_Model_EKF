"""
Tab 9 — EI Refinement & Spend-Distributed Media.

Moved out of Tab 6. Runs the two EI options on the Dependent 1 model and shows
the results for both here: a side-by-side summary, then either one as a
complete model. The models also remain selectable in Tab 6's model chooser.
"""

import streamlit as st

from modules.ui_helpers import section, need_model, info
from modules.tabs.ei_section import render_ei_section, render_ei_results


def render_tab9():
    section("09", "EI Refinement & Spend-Distributed Media")
    if not st.session_state.model_fitted:
        need_model()

    config = st.session_state.config
    df = st.session_state.df
    res = st.session_state.model_results
    target = config["target"]

    if res.get("joint_fit") or res.get("theta") is None:
        info("EI refinement and spend-distributed media apply to a single-equation "
             "Dependent 1 model. Fit one in Tab 5 · Run Model to use them here.")
        return

    render_ei_section(df, config, res, target)
    render_ei_results(df, config, res, target)
