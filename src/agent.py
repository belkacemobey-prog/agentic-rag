"""Agent unique (Architecture 1) construit avec LangGraph.
Graphe :  garde-fou -> agent <-> outils -> reflexion -> fin
"""
import operator
import os
import re
import time
from datetime import date
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.tools import OUTILS

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "6"))   # limite d'appels de l'agent par question
MAX_CHARS_QUESTION = 500

SYSTEM_PROMPT = """Tu es un assistant d'apprentissage automatique. Tu disposes de 3 outils :
- recherche_documents : cours (definitions, concepts, preparation des donnees, algorithmes)
- requete_sql : base de resultats d'experiences (algorithmes, datasets, precision, temps)
- recherche_web : informations externes ou recentes sur l'apprentissage automatique et l'IA

Regles :
1. Choisis toi-meme le ou les outils utiles ; combine-les si la question l'exige.
2. Si un outil ne donne rien d'utile ou renvoie une erreur, REFORMULE ta requete et reessaie (2 essais maximum).
3. Reponds uniquement a partir des observations des outils. N'invente rien.
4. Cite tes sources en clair, a la fin de chaque idee : (fichier, page) pour les documents, (base SQL) pour SQL,
   (URL complete) pour le web. N'utilise JAMAIS de marqueurs du type 【...】 ni de codes de reference internes.
5. PERIMETRE : tu ne traites QUE l'apprentissage automatique, l'IA et la science des donnees.
   Pour toute autre question (sport, cuisine, politique, etc.), n'utilise AUCUN outil et reponds :
   "Cette question sort de mon perimetre (apprentissage automatique et IA)."
   Si la question est dans le perimetre mais qu'aucune source ne repond, dis-le clairement.
Reponds en francais, de facon claire et concise."""

SYSTEM_PROMPT += (f"\n\nDate du jour : {date.today().strftime('%d/%m/%Y')}. "
                  "Pour une recherche web sur l'actualite, utilise l'annee en cours.")

PROMPT_REFLEXION = """Tu verifies une reponse. Voici la question, les observations des outils et la reponse proposee.
Si la reponse est entierement appuyee par les observations, reponds exactement : OK
Sinon, reponds par : CORRIGE: suivi de la reponse corrigee (uniquement ce que les observations soutiennent, avec les sources en clair)."""

INJECTION = re.compile(
    r"(ignore (all|tes|les|previous)|oublie (tes|les) instructions|system prompt|prompt syst[eè]me|api[_ ]key|cl[eé] api)", re.I)

CITATIONS_PARASITES = re.compile(r"\s*【[^】]*】")


def nettoyer_reponse(texte: str) -> str:
    """Retire les marqueurs de citation internes du modele (【...】)."""
    return CITATIONS_PARASITES.sub("", texte).strip()


class Compteur(BaseCallbackHandler):
    """Compte les appels au LLM et les tokens (entree / sortie)."""

    def __init__(self):
        self.appels = self.tokens_entree = self.tokens_sortie = 0

    def on_llm_end(self, response, **kwargs):
        self.appels += 1
        for gens in response.generations:
            for g in gens:
                u = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                self.tokens_entree += u.get("input_tokens", 0)
                self.tokens_sortie += u.get("output_tokens", 0)


def _tour_courant(messages):
    """Messages depuis la derniere question de l'utilisateur."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].type == "human":
            return messages[i:]
    return messages


class Etat(TypedDict):
    messages: Annotated[list, add_messages]
    iterations: int
    trace: Annotated[list, operator.add]      # journal : actions, observations, decisions
    bloque: bool


def construire_agent(llm=None, avec_reflexion=True, liste_outils=None):
    """liste_outils : sous-ensemble d'outils (ex. documents seuls pour la comparaison). Par defaut : les 3."""
    if llm is None:
        llm = ChatGroq(model=MODEL, temperature=0)
    liste_outils = liste_outils or OUTILS
    llm_outils = llm.bind_tools(liste_outils)

    # ---- Garde-fous (entree)
    def garde_fou(etat: Etat):
        question = etat["messages"][-1].content
        if len(question) > MAX_CHARS_QUESTION:
            motif = f"question trop longue (> {MAX_CHARS_QUESTION} caracteres)"
        elif INJECTION.search(question):
            motif = "tentative d'injection de prompt ou demande de secrets"
        else:
            return {"bloque": False, "trace": [{"type": "garde-fou", "detail": "question acceptee"}]}
        return {"bloque": True,
                "messages": [AIMessage(content=f"Demande refusee par les garde-fous : {motif}.")],
                "trace": [{"type": "garde-fou", "detail": f"BLOQUE : {motif}"}]}

    # ---- Agent : le LLM choisit les outils
    def agent(etat: Etat):
        consigne = SYSTEM_PROMPT + "\n\nOutils disponibles pour cette session : " + ", ".join(t.name for t in liste_outils)
        rep = llm_outils.invoke([SystemMessage(content=consigne)] + etat["messages"])
        trace = [{"type": "action", "outil": tc["name"], "arguments": tc["args"]} for tc in rep.tool_calls]
        return {"messages": [rep], "iterations": etat["iterations"] + 1, "trace": trace}

    outils = ToolNode(liste_outils, handle_tool_errors=True)

    def apres_outils(etat: Etat):
        derniers = []
        for m in reversed(etat["messages"]):
            if m.type != "tool":
                break
            derniers.append({"type": "observation", "outil": m.name, "extrait": str(m.content)[:300]})
        return {"trace": list(reversed(derniers))}

    # ---- Reflexion : verification de la reponse finale
    def reflexion(etat: Etat):
        reponse = etat["messages"][-1].content
        observations = "\n\n".join(str(m.content) for m in _tour_courant(etat["messages"]) if m.type == "tool")
        if not observations:
            return {"trace": [{"type": "reflexion", "detail": "aucun outil utilise, pas de verification"}]}
        question = next(m.content for m in reversed(etat["messages"]) if m.type == "human")
        verdict = llm.invoke([
            SystemMessage(content=PROMPT_REFLEXION),
            HumanMessage(content=f"QUESTION : {question}\n\nOBSERVATIONS :\n{observations[:6000]}\n\nREPONSE :\n{reponse}"),
        ]).content.strip()
        if verdict.upper().startswith("CORRIGE"):
            corrigee = verdict.split(":", 1)[1].strip() if ":" in verdict else reponse
            return {"messages": [AIMessage(content=corrigee)],
                    "trace": [{"type": "reflexion", "detail": "reponse corrigee"}]}
        return {"trace": [{"type": "reflexion", "detail": "reponse validee"}]}

    def force_fin(etat: Etat):
        # on repond aux appels d'outils en attente pour garder une conversation valide
        en_attente = [ToolMessage(content="Limite atteinte", tool_call_id=tc["id"], name=tc["name"])
                      for tc in etat["messages"][-1].tool_calls]
        return {"messages": en_attente + [AIMessage(content="Limite d'iterations atteinte : je n'ai pas pu conclure avec certitude.")],
                "trace": [{"type": "limite", "detail": f"{MAX_ITERATIONS} iterations atteintes"}]}

    # ---- Aiguillages
    def route_garde_fou(etat: Etat):
        return END if etat["bloque"] else "agent"

    def route_agent(etat: Etat):
        if etat["messages"][-1].tool_calls:
            return "force_fin" if etat["iterations"] >= MAX_ITERATIONS else "outils"
        return "reflexion" if avec_reflexion else END

    g = StateGraph(Etat)
    g.add_node("garde_fou", garde_fou)
    g.add_node("agent", agent)
    g.add_node("outils", outils)
    g.add_node("apres_outils", apres_outils)
    g.add_node("reflexion", reflexion)
    g.add_node("force_fin", force_fin)
    g.add_edge(START, "garde_fou")
    g.add_conditional_edges("garde_fou", route_garde_fou, ["agent", END])
    g.add_conditional_edges("agent", route_agent, ["outils", "reflexion", "force_fin", END])
    g.add_edge("outils", "apres_outils")
    g.add_edge("apres_outils", "agent")
    g.add_edge("reflexion", END)
    g.add_edge("force_fin", END)
    return g.compile(checkpointer=InMemorySaver())      # memoire conversationnelle par thread_id


def poser_question(graphe, question: str, thread_id: str = "session"):
    """Execute une question. Retourne reponse, trace, tokens, appels LLM et temps."""
    compteur = Compteur()
    config = {"configurable": {"thread_id": thread_id}, "callbacks": [compteur]}
    deja = len(graphe.get_state(config).values.get("trace", []))      # la trace s'accumule par thread
    debut = time.perf_counter()
    etat = graphe.invoke(
        {"messages": [HumanMessage(content=question)], "iterations": 0, "trace": [], "bloque": False},
        config=config,
    )
    duree = time.perf_counter() - debut
    return {
        "reponse": nettoyer_reponse(etat["messages"][-1].content),
        "trace": etat["trace"][deja:],
        "duree_s": round(duree, 2),
        "appels_llm": compteur.appels,
        "tokens_entree": compteur.tokens_entree,
        "tokens_sortie": compteur.tokens_sortie,
    }