import streamlit as st

from config import ROOT
from pages_ui import analytics, inspections, overview

st.set_page_config(page_title="SteelScan AI", page_icon="🔍", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown((ROOT / "assets" / "styles.css").read_text(encoding="utf-8"),
            unsafe_allow_html=True)
with st.sidebar:
    st.markdown("### SteelScan AI")
    st.caption("Surface inspection · UCS321")
    st.divider()

inspection_page = st.Page(inspections.single, title="AI Surface Inspection",
                          url_path="inspection", icon=":material/document_scanner:")


def home():
    overview.dashboard(inspection_page)


navigation = st.navigation([
    st.Page(home, title="Overview Dashboard", icon=":material/dashboard:", default=True),
    inspection_page,
    st.Page(inspections.batch, title="Batch Inspection", url_path="batch", icon=":material/layers:"),
    st.Page(analytics.show, title="Model Analytics", url_path="analytics", icon=":material/monitoring:"),
    st.Page(inspections.show_history, title="Inspection History", url_path="history", icon=":material/history:"),
    st.Page(overview.about, title="About the Model", url_path="about", icon=":material/info:"),
])
navigation.run()
