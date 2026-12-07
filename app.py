"""Five Guys · The Data Burger — Streamlit version of Project3-Shiny-App/.

Run:  streamlit run app.py
Pages are chosen with the ?page= query parameter (home | pca | data1 | data2 | ai);
the burger layers are links that set it.
"""
import streamlit as st

from core import nav, theme

st.set_page_config(page_title="Five Guys · The Data Burger", page_icon="🍔",
                   layout="wide", initial_sidebar_state="expanded")

page = nav.current_page()
theme.inject_base(None if page == "home" else page)
nav.header()

if page == "home":
    nav.home()
else:
    if page == "pca":
        from sections import pca as mod
    elif page == "data1":
        from sections import data1 as mod
    elif page == "data2":
        from sections import data2 as mod
    else:
        from sections import ai as mod
    nav.section_page(page, mod.render)
