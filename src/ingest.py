"""Ingestion : Loading, Parsing, Chunking, Embeddings, Indexing.
A lancer une fois :  python -m src.ingest
"""
import re
import unicodedata
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path("data")
CHROMA_DIR = "chroma_db"
COLLECTION = "corpus_ml"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Page d'origine de chaque page extraite (pour citer les vraies pages)
PAGE_MAP = {
    "Couillet_Apprentissage_Statistique.pdf": [5, 6, 15, 16, 17, 23, 24, 25, 36, 37, 38, 39, 43, 44, 46, 47, 51, 52, 53],
    "Djerroud_Preparation_Donnees.pdf": [3, 7, 8, 9, 17, 18, 59, 60, 61, 62, 67, 68, 69, 87, 88, 89],
    "Coudert_IA_Methodes_Chimie.pdf": [20, 21, 22, 25],
}

# Accents casses dans le PDF de Djerroud : "donn´ees" devient "données"
ACCENTS = {
    "´e": "é", "`e": "è", "ˆe": "ê", "¨e": "ë", "`a": "à", "ˆa": "â", "`u": "ù", "ˆu": "û",
    "ˆo": "ô", "ˆı": "î", "ˆi": "î", "¸c": "ç", "´E": "É", "´a": "á", "´ı": "í",
}


def nettoyer(texte):
    """Preprocessing."""
    for casse, bon in ACCENTS.items():
        texte = texte.replace(casse, bon)
    texte = unicodedata.normalize("NFKC", texte)  # ligatures
    # numero de diapo et barre de navigation (Djerroud)
    texte = re.sub(r"^\s*\d{1,3}/95\s*$", " ", texte, flags=re.M)
    texte = re.sub(r"Introduction\s+Les donn\S+\s+Dataset\s+Examiner.*?Separation", " ", texte, flags=re.S)
    # en-tetes de page (Couillet)
    texte = re.sub(r"^\s*1\.\d\. [A-ZÉÈÀ’' ,\-]+ \d+\s*$", " ", texte, flags=re.M)
    texte = re.sub(r"-\n(\w)", r"\1", texte)  # mots coupes
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"\s*\n\s*", "\n", texte)
    return texte.strip()


def charger_pages():
    """Lit chaque PDF page par page : [(source, page_extraite, page_origine, texte)]."""
    pages = []
    for pdf in sorted(DATA_DIR.glob("*.pdf")):
        mapping = PAGE_MAP.get(pdf.name, [])
        with pymupdf.open(pdf) as doc:
            for i, page in enumerate(doc):
                texte = nettoyer(page.get_text())
                if len(texte) < 30:
                    continue
                origine = mapping[i] if i < len(mapping) else i + 1
                pages.append((pdf.name, i + 1, origine, texte))
    return pages


def decouper(pages):
    """Chunking avec metadonnees source et page."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for source, p_extrait, p_origine, texte in pages:
        for j, morceau in enumerate(splitter.split_text(texte)):
            chunks.append({
                "id": f"{source}-p{p_extrait}-c{j}",
                "text": morceau,
                "meta": {"source": source, "page": p_origine, "page_extrait": p_extrait},
            })
    return chunks


def main():
    from sentence_transformers import SentenceTransformer
    import chromadb

    pages = charger_pages()
    chunks = decouper(pages)
    print(f"{len(pages)} pages lues -> {len(chunks)} chunks")

    print("Calcul des embeddings (1er lancement : telechargement du modele)...")
    model = SentenceTransformer(EMBED_MODEL)
    vecteurs = model.encode([c["text"] for c in chunks], normalize_embeddings=True,
                            show_progress_bar=True).tolist()

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
            embeddings=vecteurs, metadatas=[c["meta"] for c in chunks])
    print(f"OK : {col.count()} chunks indexes dans '{CHROMA_DIR}/'")


if __name__ == "__main__":
    main()