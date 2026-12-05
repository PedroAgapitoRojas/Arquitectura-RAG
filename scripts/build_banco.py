"""Genera data/banco.json: preguntas de opción múltiple por tema, con su fuente.

Uso:
    python -m scripts.build_banco              # todos los temas
    python -m scripts.build_banco velocidad    # solo un tema (id o parte del id)
"""
import json
import random
import sys
import time
from pathlib import Path

from google import genai
from google.genai import types

from app import config, rag
from app.temas import TEMAS

SALIDA = Path(__file__).resolve().parent.parent / "data" / "banco.json"
OBJETIVO = 12          # preguntas por tema
POR_LOTE = 5           # preguntas por llamada
MAX_LOTES = 8          # tope de llamadas por tema


def preparar_cliente():
    # timeout largo: generar varias preguntas toma más que una respuesta de chat
    rag._client = genai.Client(
        api_key=config.GOOGLE_API_KEY,
        http_options=types.HttpOptions(timeout=90000),
    )


def material_tema(tema: dict) -> list[dict]:
    vistos, material = set(), []
    for consulta in tema["consultas"]:
        emb = rag.client().models.embed_content(
            model=config.EMBEDDING_MODEL,
            contents=consulta,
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
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            clave = doc[:120]
            if dist > config.MAX_DISTANCE + 0.05 or clave in vistos or len(doc) < 150:
                continue
            vistos.add(clave)
            material.append({
                "texto": doc,
                "articulo": meta.get("articulo", "?"),
                "fuente": meta.get("fuente", "?"),
                "pagina": int(meta.get("pagina", 0)),
            })
    return material


def llamar(prompt: str):
    """Pide JSON al modelo con reintentos y cambio de modelo ante 503/429."""
    ultimo = None
    for ronda in range(4):
        for modelo in rag.modelos_generacion():
            try:
                r = rag.client().models.generate_content(
                    model=modelo,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.7, response_mime_type="application/json"
                    ),
                )
                return json.loads(r.text or "[]")
            except Exception as e:
                ultimo = e
                print(f"   aviso: {modelo} falló ({str(e)[:80]}). Reintento…")
        time.sleep(3 * (ronda + 1))
    raise ultimo


def generar_lote(material: list[dict], n: int) -> list[dict]:
    fragmentos = random.sample(material, min(4, len(material)))
    bloques = "\n\n".join(
        f"[{m['articulo']}, pág. {m['pagina']}]\n{m['texto']}" for m in fragmentos
    )
    prompt = (
        f"Genera {n} preguntas de opción múltiple para un examen de reglas de tránsito, "
        "basadas SOLO en los fragmentos dados. Varía los fragmentos y los datos que se preguntan.\n"
        "Cada pregunta: 4 opciones plausibles, solo una correcta, explicación breve, seria y precisa, "
        "sin jerga ni chistes. No preguntes por montos de multas ni puntos salvo que el fragmento los diga.\n"
        'Devuelve SOLO un arreglo JSON con objetos: {"pregunta": str, "opciones": [str, str, str, str], '
        '"correcta": 0-3, "explicacion": str, "articulo": "etiqueta exacta del fragmento, ej. Artículo 50"}.\n\n'
        f"FRAGMENTOS:\n{bloques}"
    )
    datos = llamar(prompt)
    if isinstance(datos, dict):
        datos = datos.get("preguntas", [])

    por_articulo = {m["articulo"]: m for m in fragmentos}
    salida = []
    for item in datos:
        try:
            ops, idx = [str(o) for o in item["opciones"]], int(item["correcta"])
            if len(ops) != 4 or not 0 <= idx < 4 or len(set(ops)) != 4:
                continue
            correcta_txt = ops[idx]
            random.shuffle(ops)  # el modelo suele sesgar la posición de la correcta
            src = por_articulo.get(item.get("articulo"), fragmentos[0])
            salida.append({
                "pregunta": str(item["pregunta"]).strip(),
                "opciones": ops,
                "correcta": ops.index(correcta_txt),
                "explicacion": str(item["explicacion"]).strip(),
                "articulo": src["articulo"],
                "fuente": src["fuente"],
                "pagina": src["pagina"],
                "fragmento": src["texto"][:500] + ("…" if len(src["texto"]) > 500 else ""),
            })
        except (KeyError, TypeError, ValueError):
            continue
    return salida


def cargar_existente() -> dict:
    if SALIDA.exists():
        return json.loads(SALIDA.read_text(encoding="utf-8"))
    return {"temas": {}}


def guardar(banco: dict):
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps(banco, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    filtro = sys.argv[1].lower() if len(sys.argv) > 1 else None
    preparar_cliente()
    banco = cargar_existente()

    for tema in TEMAS:
        if filtro and filtro not in tema["id"]:
            continue
        actual = banco["temas"].get(tema["id"], {"preguntas": []})
        if len(actual["preguntas"]) >= OBJETIVO:
            print(f"✓ {tema['titulo']}: ya tiene {len(actual['preguntas'])} preguntas")
            continue

        print(f"→ {tema['titulo']}")
        material = material_tema(tema)
        if len(material) < 2:
            print("   poco material en el reglamento para este tema; lo salto")
            continue
        print(f"   {len(material)} fragmentos encontrados")

        preguntas = list(actual["preguntas"])
        vistas = {p["pregunta"].lower() for p in preguntas}
        for _ in range(MAX_LOTES):
            if len(preguntas) >= OBJETIVO:
                break
            try:
                nuevas = generar_lote(material, POR_LOTE)
            except Exception as e:
                print(f"   lote fallido: {str(e)[:100]}")
                continue
            for p in nuevas:
                if p["pregunta"].lower() not in vistas:
                    vistas.add(p["pregunta"].lower())
                    preguntas.append(p)
            print(f"   {len(preguntas)}/{OBJETIVO}")

        banco["temas"][tema["id"]] = {
            "titulo": tema["titulo"],
            "palabras": tema["palabras"],
            "preguntas": preguntas[:OBJETIVO],
        }
        guardar(banco)  # guarda tras cada tema: si se corta, no pierdes lo hecho

    total = sum(len(t["preguntas"]) for t in banco["temas"].values())
    print(f"\nListo: {total} preguntas en {SALIDA}")


if __name__ == "__main__":
    main()