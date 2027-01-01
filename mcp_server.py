"""Serveur MCP exposant l'outil SQL (lecture seule).  Lancement : python mcp_server.py"""
from mcp.server.fastmcp import FastMCP

from src.tools import SCHEMA_SQL, executer_sql

mcp = FastMCP("ml-sql")


@mcp.tool(description="Interroge la base SQL des experiences d'apprentissage automatique (algorithmes, "
                      "datasets, resultats). Entree : UNE requete SQLite SELECT (jointures, filtres, "
                      "agregations). Lecture seule.\n" + SCHEMA_SQL)
def requete_sql(requete: str) -> str:
    try:
        colonnes, lignes = executer_sql(requete)
    except Exception as e:
        return f"ERREUR SQL : {e}"
    if not lignes:
        return "Aucun resultat pour cette requete."
    return " | ".join(colonnes) + "\n" + "\n".join(" | ".join(str(v) for v in l) for l in lignes)


if __name__ == "__main__":
    mcp.run(transport="stdio")