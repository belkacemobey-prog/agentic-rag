"""Interface Streamlit :  streamlit run app.py"""
import streamlit as st

from src.generator import SEUIL_DISTANCE, answer
from src.retriever import retrieve

st.set_page_config(page_title="RAG - Apprentissage automatique", page_icon="📚")
st.title("📚 Assistant RAG - Apprentissage automatique")
st.caption("Repond uniquement a partir des documents du corpus (Couillet, Djerroud, Coudert).")

if "historique" not in st.session_state:
    st.session_state.historique = []

with st.sidebar:
    k = st.slider("Nombre de passages (Top-k)", 2, 8, 4)
    diagnostic = st.checkbox("Mode diagnostic")
    if st.button("Effacer l'historique"):
        st.session_state.historique = []

question = st.text_input("Posez votre question :")

if st.button("Envoyer") and question.strip():
    try:
        chunks = retrieve(question, k=k)
        with st.spinner("Generation de la reponse..."):
            reponse, utilises = answer(question, chunks)
        st.session_state.historique.append(
            {"question": question, "reponse": reponse, "utilises": utilises, "chunks": chunks}
        )
    except Exception as e:
        st.error(f"Erreur : {e}")

for i, h in enumerate(reversed(st.session_state.historique)):
    st.markdown(f"**Question :** {h['question']}")
    st.markdown(f"**Reponse :** {h['reponse']}")
    if h["utilises"]:
        st.markdown("**Sources :**")
        for s, p in sorted({(c["source"], c["page"]) for c in h["utilises"]}):
            st.markdown(f"- {s}, page {p}")
    if diagnostic and i == 0:
        with st.expander("Diagnostic : passages recuperes", expanded=True):
            st.write(f"Seuil de distance : {SEUIL_DISTANCE} (distance faible = plus pertinent)")
            for c in h["chunks"]:
                etat = "retenu" if c["distance"] <= SEUIL_DISTANCE else "ecarte"
                st.markdown(f"**{c['source']}, p. {c['page']}** - distance {c['distance']:.3f} ({etat})")
                st.text(c["text"][:500])
    st.divider()