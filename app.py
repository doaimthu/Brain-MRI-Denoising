
import streamlit as st

st.set_page_config(
    page_title="NeuroVision AI",
    page_icon="🧠",
    layout="wide"
)

# Define pages
home = st.Page(
    "home.py",
    title="Home",
    icon="🏠",
    default=True
)

denoising = st.Page(
    "pages/1_MRI_Denoising.py",
    title="MRI Denoising",
    icon="🧠"
)

# Navigation
pg = st.navigation([home, denoising])

pg.run()
