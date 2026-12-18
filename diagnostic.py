import pymupdf
from collections import Counter
from sentence_transformers import SentenceTransformer
import chromadb
from src.ingest import (charger_pages, decouper, EMBED_MODEL, CHROMA_DIR,
                        COLLECTION, CHUNK_SIZE, CHUNK_OVERLAP)

pages = charger_pages()
print("=== 1. DOCUMENTS CHARGES ===")
for src, n in Counter(p[0] for p in pages).items():
    print(f"{src} : {n} pages")

print("\n=== 2. TEXTE AVANT / APRES PRETRAITEMENT (Djerroud, page 61) ===")
brut = pymupdf.open("data/Djerroud_Preparation_Donnees.pdf")[8].get_text()
propre = next(p[3] for p in pages if "Djerroud" in p[0] and p[2] == 61)
print("--- AVANT ---\n", brut[:350])
print("--- APRES ---\n", propre[:350])

chunks = decouper(pages)
print("\n=== 3. CHUNKS ===")
print(f"chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP}, unite=caracteres, total={len(chunks)} chunks")
for c in (chunks[0], chunks[len(chunks) // 2]):
    print("\nid:", c["id"], "\nmetadonnees:", c["meta"], "\ntexte:", c["text"][:300])

print("\n=== 4. EMBEDDINGS ET INDEX ===")
model = SentenceTransformer(EMBED_MODEL)
print("modele:", EMBED_MODEL, "| dimension:", model.get_sentence_embedding_dimension())
col = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION)
print("vecteurs indexes:", col.count(), "| index: HNSW, distance cosinus")