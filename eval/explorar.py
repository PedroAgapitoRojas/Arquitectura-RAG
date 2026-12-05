"""Muestra qué recupera el RAG por pregunta, con distancias.
Uso: python -m eval.explorar"""
import json
import time
from pathlib import Path

from google.genai import types

from app import config, rag

casos = json.loads((Path(__file__).parent / "preguntas.json").read_text(encoding="utf-8"))

for c in casos:
    emb = rag.client().models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents=c["pregunta"],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=config.EMBEDDING_DIM,
        ),
    )
    res = rag.coleccion().query(
        query_embeddings=[emb.embeddings[0].values],
        n_results=5,
        include=["documents", "metadatas", "distances"],
    )
    tipo = "FUERA DE TEMA" if c["articulo_esperado"] is None else "REGLAMENTO"
    print(f"\n[{tipo}] {c['pregunta']}")
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        marca = "✓" if dist <= config.MAX_DISTANCE else "✗"
        print(f"  {marca} {dist:.3f} | {meta['articulo']} | pág. {meta['pagina']} | {doc[:90]!r}")
    time.sleep(1)