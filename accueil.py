"""Entree de l'application : l'analyse de video d'abord, le coach de signes ensuite.

    streamlit run accueil.py
"""
import streamlit as st

st.navigation([st.Page("pages/1_Actions_du_quotidien.py", title="Analyser une vidéo", icon="🎬", default=True),
               st.Page("app.py", title="Coach de signes", icon="🤟")]).run()
