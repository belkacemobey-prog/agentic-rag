"""Les trois outils de l'agent : Documents, SQL, Web."""
import re
import sqlite3
from pathlib import Path

from langchain_core.tools import tool

DB_PATH = Path("db/ml.db")
MAX_LIGNES = 50

SCHEMA_SQL = """Tables SQLite :
algorithmes(id, nom, famille, type_apprentissage)      -- type_apprentissage : 'supervise' ou 'non supervise'
datasets(id, nom, domaine, nb_exemples, nb_variables, tache)
experiences(id, algorithme_id -> algorithmes.id, dataset_id -> datasets.id, precision, temps_entrainement_s)"""


# ---------------------------------------------------------------- Documents
@tool
def recherche_documents(question: str) -> str:
    """Cherche dans les cours d'apprentissage automatique (definitions, concepts, preparation des donnees,
    surapprentissage, supervise/non supervise, kNN, SVM, arbres, reseaux de neurones).
    Entree : une question ou des mots-cles en francais."""
    from src.generator import filtrer
    from src.retriever import retrieve

    chunks = filtrer(retrieve(question, k=4))
    if not chunks:
        return "Aucun passage pertinent trouve dans les documents."
    return "\n\n".join(f"[{c['source']}, page {c['page']}]\n{c['text']}" for c in chunks)


# ---------------------------------------------------------------------- SQL
def verifier_sql(requete: str) -> str:
    """Garde-fou : une seule requete SELECT (ou WITH ... SELECT), rien d'autre."""
    q = requete.strip().rstrip(";").strip()
    if ";" in q:
        raise ValueError("Une seule requete est autorisee.")
    if not re.match(r"(?is)^\s*(select|with)\b", q):
        raise ValueError("Seules les requetes SELECT sont autorisees (lecture seule).")
    if re.search(r"(?i)\b(insert|update|delete|drop|alter|create|replace|attach|pragma|vacuum)\b", q):
        raise ValueError("Mot-cle interdit : acces en lecture seule.")
    return q


def executer_sql(requete: str, db_path: Path = DB_PATH):
    q = verifier_sql(requete)
    # Base ouverte en lecture seule (2e protection, au niveau de SQLite)
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        cur = con.execute(q)
        colonnes = [d[0] for d in cur.description]
        lignes = cur.fetchmany(MAX_LIGNES)
    finally:
        con.close()
    return colonnes, lignes


@tool(description="Interroge la base SQL des experiences d'apprentissage automatique (algorithmes, datasets, "
                  "resultats : precision, temps). Entree : UNE requete SQLite SELECT que tu ecris toi-meme "
                  "(jointures, filtres, agregations autorises).\n" + SCHEMA_SQL)
def requete_sql(requete: str) -> str:
    try:
        colonnes, lignes = executer_sql(requete)
    except Exception as e:
        return f"ERREUR SQL : {e}. Corrige la requete (schema : {SCHEMA_SQL})"
    if not lignes:
        return "Aucun resultat pour cette requete."
    entete = " | ".join(colonnes)
    return entete + "\n" + "\n".join(" | ".join(str(v) for v in l) for l in lignes)


# ---------------------------------------------------------------------- Web
@tool
def recherche_web(requete: str) -> str:
    """Recherche sur le Web des informations externes ou recentes (actualites, nouveautes, definitions
    absentes des cours). Entree : mots-cles de recherche. Retourne titres, extraits et URL des sources."""
    try:
        from ddgs import DDGS

        resultats = DDGS().text(requete, max_results=4)
    except Exception as e:
        return f"ERREUR recherche web : {e}"
    if not resultats:
        return "Aucun resultat web."
    return "\n\n".join(f"{r['title']}\n{r['body']}\nSource : {r['href']}" for r in resultats)


OUTILS = [recherche_documents, requete_sql, recherche_web]