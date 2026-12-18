"""Context Augmentation + Answer Generation (Groq)."""
import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
SEUIL_DISTANCE = float(os.getenv("SEUIL_DISTANCE", "0.60"))
MSG_INSUFFISANT = "Information insuffisante dans le corpus."

CONSIGNE = """Tu es un assistant qui repond aux questions sur un corpus de cours d'apprentissage automatique.
Regles strictes :
- Reponds UNIQUEMENT a partir du contexte ci-dessous, sans utiliser tes connaissances generales.
- Si le contexte ne permet pas de repondre, reponds exactement : "Information insuffisante dans le corpus."
- Reponds en francais, de facon claire et concise.
- N'invente rien. Si la reponse est partielle, dis-le."""


def filtrer(chunks, seuil=SEUIL_DISTANCE):
    """Garde les chunks assez proches de la question."""
    return [c for c in chunks if c["distance"] <= seuil]


def construire_prompt(question, chunks):
    contexte = "\n\n".join(
        f"[Extrait {i} - {c['source']}, page {c['page']}]\n{c['text']}"
        for i, c in enumerate(chunks, 1)
    )
    return f"{CONSIGNE}\n\nCONTEXTE :\n{contexte}\n\nQUESTION : {question}\n\nREPONSE :"


def answer(question, chunks):
    """Retourne (reponse, chunks_utilises)."""
    pertinents = filtrer(chunks)
    if not pertinents:  # rien de pertinent : on n'appelle pas le LLM
        return MSG_INSUFFISANT, []
    cle = os.getenv("GROQ_API_KEY")
    if not cle:
        raise RuntimeError("GROQ_API_KEY manquante : verifie ton fichier .env")
    rep = Groq(api_key=cle).chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "user", "content": construire_prompt(question, pertinents)}],
    )
    texte = rep.choices[0].message.content.strip()
    if texte.startswith("Information insuffisante"):
        return MSG_INSUFFISANT, []
    return texte, pertinents