"""Ingesta: PDF/TXT -> chunks por artículo -> embeddings Gemini -> ChromaDB."""
import re
import time
from bisect import bisect_right
from pathlib import Path

import chromadb
from google import genai
from google.genai import types
from pypdf import PdfReader

from app import config

ARTICULO_RE = re.compile(r"(?m)^\s*[\"“”«'‘’]?\s*(Art[íi]culo\s+\d+[°º]?(?:-[A-Z])?)")
BATCH_SIZE = 50


def limpiar(texto: str) -> str:
    texto = texto.replace("\x00", "")
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def leer_documento(ruta: Path) -> tuple[str, list[int]]:
    """Devuelve el texto completo y el offset donde empieza cada página."""
    if ruta.suffix.lower() == ".pdf":
        paginas = [limpiar(p.extract_text() or "") for p in PdfReader(ruta).pages]
    else:
        paginas = [limpiar(ruta.read_text(encoding="utf-8"))]

    texto, offsets = "", []
    for pagina in paginas:
        offsets.append(len(texto))
        texto += pagina + "\n"
    return texto, offsets


def partir_largo(texto: str) -> list[str]:
    """Divide un bloque largo con solapamiento, cortando en salto de línea o punto."""
    if len(texto) <= config.CHUNK_MAX_CHARS:
        return [texto]
    partes, inicio = [], 0
    while inicio < len(texto):
        fin = min(inicio + config.CHUNK_MAX_CHARS, len(texto))
        if fin < len(texto):
            corte = max(texto.rfind("\n", inicio, fin), texto.rfind(". ", inicio, fin))
            if corte > inicio + config.CHUNK_MAX_CHARS // 2:
                fin = corte + 1
        partes.append(texto[inicio:fin].strip())
        if fin >= len(texto):
            break
        inicio = fin - config.CHUNK_OVERLAP
    return [p for p in partes if p]


def generar_chunks(ruta: Path) -> list[dict]:
    texto, offsets = leer_documento(ruta)
    marcas = [(m.start(), m.group(1)) for m in ARTICULO_RE.finditer(texto)]

    # Bloques: preámbulo + un bloque por artículo
    limites = [0] + [pos for pos, _ in marcas] + [len(texto)]
    etiquetas = ["Preámbulo"] + [etq for _, etq in marcas]

    chunks = []
    for i, etiqueta in enumerate(etiquetas):
        inicio, fin = limites[i], limites[i + 1]
        bloque = texto[inicio:fin].strip()
        if len(bloque) < 40:
            continue
        pagina = bisect_right(offsets, inicio)  # páginas desde 1
        for j, parte in enumerate(partir_largo(bloque)):
            chunks.append({
                "id": f"{ruta.stem}-{i}-{j}",
                "texto": parte,
                "meta": {"fuente": ruta.name, "pagina": pagina, "articulo": etiqueta},
            })
    return chunks


def embeber(client: genai.Client, textos: list[str]) -> list[list[float]]:
    for intento in range(5):
        try:
            resp = client.models.embed_content(
                model=config.EMBEDDING_MODEL,
                contents=textos,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=config.EMBEDDING_DIM,
                ),
            )
            return [e.values for e in resp.embeddings]
        except Exception as e:
            espera = 15 * (intento + 1)
            print(f"  Error ({e}). Reintentando en {espera}s...")
            time.sleep(espera)
    raise RuntimeError("No se pudo generar embeddings tras varios intentos.")


def main():
    if not config.GOOGLE_API_KEY:
        raise SystemExit("Falta GOOGLE_API_KEY en el archivo .env")

    archivos = sorted(p for p in config.RAW_DIR.iterdir()
                      if p.suffix.lower() in {".pdf", ".txt"})
    if not archivos:
        raise SystemExit(f"No hay PDF/TXT en {config.RAW_DIR}")

    client = genai.Client(api_key=config.GOOGLE_API_KEY)
    db = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    coleccion = db.get_or_create_collection(
        config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    for ruta in archivos:
        chunks = generar_chunks(ruta)
        print(f"{ruta.name}: {len(chunks)} fragmentos")
        if not chunks:
            print("  Sin texto extraíble. ¿Es un PDF escaneado? Necesitaría OCR.")
            continue
        for i in range(0, len(chunks), BATCH_SIZE):
            lote = chunks[i:i + BATCH_SIZE]
            vectores = embeber(client, [c["texto"] for c in lote])
            coleccion.upsert(
                ids=[c["id"] for c in lote],
                documents=[c["texto"] for c in lote],
                embeddings=vectores,
                metadatas=[c["meta"] for c in lote],
            )
            print(f"  {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)}")
            time.sleep(2)  # cuidar el límite de peticiones del plan gratuito

    print(f"Listo. Total en la colección: {coleccion.count()}")


if __name__ == "__main__":
    main()