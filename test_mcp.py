"""Client de test : se connecte au serveur MCP et appelle l'outil."""
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    params = StdioServerParameters(command=sys.executable, args=["mcp_server.py"])
    async with stdio_client(params) as (lire, ecrire):
        async with ClientSession(lire, ecrire) as session:
            await session.initialize()
            outils = await session.list_tools()
            print("Outils exposes :", [t.name for t in outils.tools])
            print("Description :", outils.tools[0].description[:90], "...")
            r = await session.call_tool("requete_sql", {"requete":
                "SELECT a.nom, AVG(e.precision) p FROM experiences e JOIN algorithmes a ON a.id=e.algorithme_id GROUP BY a.nom ORDER BY p DESC"})
            print(r.content[0].text)
            r = await session.call_tool("requete_sql", {"requete": "DROP TABLE datasets"})
            print(r.content[0].text)


asyncio.run(main())