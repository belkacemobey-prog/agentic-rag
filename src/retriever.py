"""Retrieval : Top-k dans Chroma."""
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from src.ingest import CHROMA_DIR, COLLECTION, EMBED_MODEL


@lru_cache(maxsize=1)
def _model():
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def _collection():
    return chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION)


def retrieve(question, k=4):
    """Retourne les k chunks les plus proches : [{text, source, page, distance}].
    distance cosinus : 0 = identique, plus grand = moins pertinent."""
    vecteur = _model().encode([question], normalize_embeddings=True).tolist()
    res = _collection().query(query_embeddings=vecteur, n_results=k)
    return [
        {"text": doc, "source": meta["source"], "page": meta["page"], "distance": dist}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]