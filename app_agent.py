"""Interface Streamlit de l'Agentic RAG :  streamlit run app_agent.py"""
import uuid

import streamlit as st


from src.agent import MAX_ITERATIONS, MODEL, construire_agent, poser_question

st.set_page_config(page_title="Agentic RAG - ML", page_icon="🤖")
st.title("🤖 Agentic RAG - Apprentissage automatique")
st.caption(f"Agent unique (LangGraph) avec 3 outils : Documents, SQL, Web. Modele : {MODEL}")


@st.cache_resource
def charger_agent():
    return construire_agent()


agent = charger_agent()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.historique = []

with st.sidebar:
    st.write(f"Limite d'iterations : {MAX_ITERATIONS}")
    if st.button("Nouvelle conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.historique = []

question = st.chat_input("Posez votre question...")
if question:
    with st.spinner("L'agent travaille..."):
        try:
            res = poser_question(agent, question, st.session_state.thread_id)
        except Exception as e:
            res = {"reponse": f"Erreur : {e}", "trace": [], "duree_s": 0,
                   "appels_llm": 0, "tokens_entree": 0, "tokens_sortie": 0}
    st.session_state.historique.append((question, res))

for q, res in st.session_state.historique:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(res["reponse"])
        st.caption(f"{res['duree_s']} s | {res['appels_llm']} appels LLM | "
                   f"{res['tokens_entree']} tokens entree | {res['tokens_sortie']} tokens sortie")
        with st.expander("Trace de l'agent (actions, observations, sources)"):
            for etape in res["trace"]:
                st.json(etape)