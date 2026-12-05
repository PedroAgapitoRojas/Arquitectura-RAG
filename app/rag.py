"""Lógica RAG: recuperación en ChromaDB + generación con Gemini."""
import json
import logging
import random
import re
import time
import unicodedata
from difflib import SequenceMatcher

import chromadb
from google import genai
from google.genai import types

from app import config

log = logging.getLogger("rag")

_client = None
_coleccion = None


def client() -> genai.Client:
    global _client
    if _client is None:
        if not config.GOOGLE_API_KEY:
            raise RuntimeError("Falta GOOGLE_API_KEY en el archivo .env")
        _client = genai.Client(
            api_key=config.GOOGLE_API_KEY,
            http_options=types.HttpOptions(timeout=20000),  # 20 s máximo por llamada
        )
    return _client


def coleccion():
    global _coleccion
    if _coleccion is None:
        db = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        _coleccion = db.get_collection(config.COLLECTION_NAME)  # falla si no hubo ingesta
    return _coleccion


def modelos_generacion() -> list[str]:
    """Modelos a probar en orden. Usa GENERATION_MODELS de config si existe."""
    return list(getattr(config, "GENERATION_MODELS", None) or [config.GENERATION_MODEL])


# ---------- Respuestas fijas (sin gastar API) ----------
SALUDOS = [
    "Hola. Soy tu instructor de tránsito. Puedes consultarme sobre el reglamento, practicar con preguntas o hacer un simulacro.",
    "Hola, ¿en qué puedo ayudarte? Puedo explicarte el reglamento citando el artículo correspondiente.",
]
DESPEDIDAS = [
    "Con gusto. Cuando quieras, seguimos practicando. Conduce con precaución.",
    "De nada. Aquí estaré cuando necesites repasar. ¡Éxitos con tu examen!",
]
SIN_INFO = [
    "No encuentro ese tema en el reglamento cargado y prefiero no darte información sin sustento. "
    "Prueba reformulando la pregunta o consulta la fuente oficial del MTC.",
    "El reglamento cargado no contiene información suficiente sobre esa consulta. "
    "Intenta con otras palabras o revisa la norma oficial.",
]
REPETIDA = [
    "Ya consultaste esto antes; te lo explico nuevamente:",
    "Esta pregunta ya apareció en la conversación. Aquí va de nuevo:",
]

SYSTEM_PROMPT = """Eres un instructor experto en el reglamento de tránsito del Perú. Orientas a conductores con precisión y claridad.

REGLAS ESTRICTAS:
1. Responde ÚNICAMENTE con la información del CONTEXTO que se te da. No uses conocimiento externo.
2. Si el CONTEXTO no contiene la respuesta, responde exactamente: SIN_INFO
3. Cita siempre el artículo, por ejemplo (Art. 50), según las etiquetas del CONTEXTO.
4. No inventes artículos, montos de multas ni puntos.
5. Empieza con la respuesta directa en una o dos frases; si hace falta, añade el detalle justo. Máximo ~150 palabras.
6. Tono profesional, claro y cercano. No uses modismos, jerga, bromas ni emojis.
7. Si la consulta es sobre defenderse de una papeleta o un trámite legal, termina con:
   "Esto es informativo y no reemplaza asesoría legal."
8. Menciona que la información corresponde al texto cargado, no necesariamente a la norma vigente hoy,
   solo cuando el usuario pregunte por montos, plazos o vigencia."""


# ---------- Modo tutor: ruta de aprendizaje ----------
RUTA = [
    {"titulo": "Semáforos y señales", "claves": ["semaforo", "senales", "senal"],
     "consulta": "significado de las luces del semáforo"},
    {"titulo": "Preferencia de paso y rotondas", "claves": ["preferencia", "rotonda", "derecho de paso", "ceder el paso"],
     "consulta": "derecho de paso y preferencia en intersecciones y rotondas"},
    {"titulo": "Límites de velocidad", "claves": ["velocidad"],
     "consulta": "límites máximos de velocidad"},
    {"titulo": "Adelantar con seguridad", "claves": ["adelant", "sobrepaso"],
     "consulta": "prohibiciones para adelantar"},
    {"titulo": "Luces y bocina", "claves": ["luces", "bocina", "claxon"],
     "consulta": "uso de las luces y de la bocina del vehículo"},
    {"titulo": "Cinturón y reglas del conductor", "claves": ["cinturon", "reglas del conductor"],
     "consulta": "uso del cinturón de seguridad y reglas generales para el conductor"},
    {"titulo": "Estacionamiento", "claves": ["estacion", "parquear"],
     "consulta": "prohibición de estacionamiento"},
    {"titulo": "Peatones", "claves": ["peaton"],
     "consulta": "derecho de paso del peatón"},
    {"titulo": "Alcohol y conducción", "claves": ["alcohol", "ebriedad", "borracho"],
     "consulta": "conducir bajo la influencia de bebidas alcohólicas"},
]

RE_ENSENAR = re.compile(r"\b(ensename|ensenarme|ensenar|ensenas|explicame|aprender|estudiar|repasar|vamos con)\b")
RE_RUTA = re.compile(r"(por donde emp|ruta de aprendizaje|armame una ruta|desde cero|soy principiante|"
                     r"no se nada|plan de estudio|que temas|que puedo aprender)")

MENSAJE_RUTA = (
    "Claro, con gusto. Te propongo una ruta para aprender el reglamento paso a paso: cada tema es una "
    "lección breve con su artículo citado, y al final puedes practicar con preguntas de ese tema.\n\n"
    "Puedes empezar por el primero (Semáforos y señales) o elegir el que más te interese. "
    "¿Por dónde quieres comenzar?"
)

SUGERENCIAS_INICIO = [
    {"texto": "Quiero aprender desde cero", "tipo": "pregunta"},
    {"texto": "¿Quién tiene la preferencia en una rotonda?", "tipo": "pregunta"},
]

TUTOR_PROMPT = """Eres un instructor experto en el reglamento de tránsito del Perú. Enseñas con paciencia a quien se prepara para su examen de conducir.

REGLAS ESTRICTAS:
1. Enseña ÚNICAMENTE con la información del CONTEXTO. No uses conocimiento externo ni inventes artículos, cifras o multas.
2. Si el CONTEXTO no alcanza para enseñar el tema, responde exactamente: SIN_INFO
3. Explica de 3 a 5 ideas clave en lenguaje sencillo. Puedes dar un ejemplo cotidiano solo para ilustrar una regla del CONTEXTO, sin agregar reglas nuevas.
4. Cita el artículo entre paréntesis, por ejemplo (Art. 162), según las etiquetas del CONTEXTO.
5. Tono profesional, claro y cercano. No uses modismos, jerga ni emojis. Las cifras y sanciones van precisas.
6. Máximo ~180 palabras. Cierra invitando a practicar el tema con una pregunta corta."""


# ---------- Utilidades ----------
def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9 ]", "", texto).strip()


def es_saludo(n: str) -> bool:
    return len(n) < 30 and bool(re.match(r"^(hola|holi|ola|buenas|buenos dias|hey|que tal|habla)\b", n))


def es_despedida(n: str) -> bool:
    return len(n) < 30 and bool(re.match(r"^(gracias|muchas gracias|chau|chao|adios|nos vemos|listo gracias)\b", n))


def veces_repetida(pregunta: str, historial) -> int:
    n = normalizar(pregunta)
    return sum(
        1 for t in historial
        if t.rol == "user" and SequenceMatcher(None, n, normalizar(t.contenido)).ratio() > 0.85
    )


def detectar_tema(n: str):
    for m in RUTA:
        if normalizar(m["titulo"]) in n:
            return m
    for m in RUTA:
        if any(k in n for k in m["claves"]):
            return m
    return None


def clasificar(n: str):
    """n = texto normalizado. Devuelve ('consulta'|'ruta'|'leccion', módulo o None)."""
    if not (RE_ENSENAR.search(n) or RE_RUTA.search(n)):
        return "consulta", None
    modulo = detectar_tema(n)
    return ("leccion", modulo) if modulo else ("ruta", None)


def _sugerencias_ruta() -> list[dict]:
    return [{"texto": f"Enséñame: {m['titulo']}", "tipo": "pregunta"} for m in RUTA]


def _fuentes(fragmentos: list[dict]) -> list[dict]:
    vistos, fuentes = set(), []
    for f in fragmentos:
        clave = (f["articulo"], f["pagina"])
        if clave in vistos:
            continue
        vistos.add(clave)
        fuentes.append({
            "articulo": f["articulo"], "fuente": f["fuente"], "pagina": f["pagina"],
            "fragmento": f["texto"][:400] + ("…" if len(f["texto"]) > 400 else ""),
        })
    return fuentes


# ---------- Recuperación ----------
def recuperar(pregunta: str, historial=(), max_dist: float | None = None) -> list[dict]:
    limite = config.MAX_DISTANCE if max_dist is None else max_dist
    consulta = pregunta
    if historial and len(pregunta) < 40:  # pregunta corta: darle contexto con la anterior
        previas = [t.contenido for t in historial if t.rol == "user"]
        if previas:
            consulta = previas[-1] + " " + pregunta

    emb = client().models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents=consulta,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=config.EMBEDDING_DIM,
        ),
    )
    res = coleccion().query(
        query_embeddings=[emb.embeddings[0].values],
        n_results=config.TOP_K,
        include=["documents", "metadatas", "distances"],
    )
    encontrados = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        log.info("distancia=%.3f %s", dist, meta.get("articulo"))
        if dist <= limite:
            encontrados.append({
                "texto": doc,
                "articulo": meta.get("articulo", "?"),
                "fuente": meta.get("fuente", "?"),
                "pagina": int(meta.get("pagina", 0)),
                "distancia": round(dist, 3),
            })
    return encontrados


# ---------- Configuración por modelo (con respaldos) ----------
def _config_chat(thinking: str | None, sistema: str = SYSTEM_PROMPT) -> types.GenerateContentConfig:
    kwargs = dict(
        system_instruction=sistema,
        temperature=0.2,
        max_output_tokens=800,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    if thinking:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking)
    return types.GenerateContentConfig(**kwargs)


def _intentos(sistema: str = SYSTEM_PROMPT):
    """Pares (modelo, configuración) en orden de prueba.

    Los modelos 'lite' van sin thinking. Los demás: primero thinking bajo y, si
    el modelo lo rechaza, sin thinking.
    """
    for modelo in modelos_generacion():
        if "lite" in modelo:
            yield modelo, _config_chat(None, sistema)
        else:
            yield modelo, _config_chat("low", sistema)
            yield modelo, _config_chat(None, sistema)


# ---------- Consulta (chat) ----------
def _preparar(pregunta: str, historial):
    """Devuelve (respuesta_directa, datos). Si hay respuesta directa, no se llama al modelo."""
    n = normalizar(pregunta)

    intencion, modulo = clasificar(n)
    if intencion == "ruta":
        return {"respuesta": MENSAJE_RUTA, "fuentes": [], "sugerencias": _sugerencias_ruta()}, None
    if intencion == "leccion":
        return _preparar_leccion(modulo)

    if es_saludo(n):
        return {"respuesta": random.choice(SALUDOS), "fuentes": [], "sugerencias": SUGERENCIAS_INICIO}, None
    if es_despedida(n):
        return {"respuesta": random.choice(DESPEDIDAS), "fuentes": []}, None

    nota = random.choice(REPETIDA) + "\n\n" if veces_repetida(pregunta, historial) >= 2 else ""

    t0 = time.perf_counter()
    fragmentos = recuperar(pregunta, historial)
    log.info("TIEMPO busqueda=%.2fs", time.perf_counter() - t0)
    if not fragmentos:
        return {"respuesta": random.choice(SIN_INFO), "fuentes": []}, None

    contexto = "\n\n".join(
        f"[{f['articulo']} | {f['fuente']} | pág. {f['pagina']}]\n{f['texto']}" for f in fragmentos
    )
    contenidos = [
        types.Content(role=t.rol, parts=[types.Part(text=t.contenido)])
        for t in historial[-config.HISTORY_TURNS:]
    ]
    contenidos.append(types.Content(role="user", parts=[types.Part(
        text=f"CONTEXTO:\n{contexto}\n\nPREGUNTA DEL CONDUCTOR: {pregunta}"
    )]))

    return None, {"nota": nota, "contenidos": contenidos, "fuentes": _fuentes(fragmentos),
                  "sistema": SYSTEM_PROMPT, "sugerencias": []}


def _preparar_leccion(modulo: dict):
    """Lección breve de un tema de la ruta, con su prompt de tutor y botones de continuación."""
    fragmentos = recuperar(modulo["consulta"], max_dist=getattr(config, "LESSON_MAX_DISTANCE", 0.50))
    if not fragmentos:
        return {"respuesta": random.choice(SIN_INFO), "fuentes": []}, None

    contexto = "\n\n".join(
        f"[{f['articulo']} | pág. {f['pagina']}]\n{f['texto']}" for f in fragmentos
    )
    contenidos = [types.Content(role="user", parts=[types.Part(
        text=f"TEMA: {modulo['titulo']}\n\nCONTEXTO:\n{contexto}"
    )])]
    i = RUTA.index(modulo)
    sugerencias = [{"texto": "Practicar este tema", "tipo": "practicar", "tema": modulo["titulo"]}]
    if i + 1 < len(RUTA):
        sugerencias.append({"texto": f"Enséñame: {RUTA[i + 1]['titulo']}", "tipo": "pregunta"})
    sugerencias.append({"texto": "Quiero aprender desde cero", "tipo": "pregunta"})
    return None, {"nota": "", "contenidos": contenidos, "fuentes": _fuentes(fragmentos),
                  "sistema": TUTOR_PROMPT, "sugerencias": sugerencias}


def responder(pregunta: str, historial) -> dict:
    """Versión sin streaming (la usa /api/chat). Prueba modelos y configuraciones, con reintentos."""
    directo, d = _preparar(pregunta, historial)
    if directo:
        return directo

    resp, ultimo = None, None
    for ronda in range(2):
        for modelo, cfg in _intentos(d["sistema"]):
            t0 = time.perf_counter()
            try:
                resp = client().models.generate_content(
                    model=modelo, contents=d["contenidos"], config=cfg,
                )
                log.info("TIEMPO %s llm=%.2fs", modelo, time.perf_counter() - t0)
                break
            except Exception as e:
                ultimo = e
                log.warning("Modelo %s falló (%s). Pruebo con el siguiente.", modelo, str(e)[:120])
        if resp is not None:
            break
        time.sleep(1.5)
    if resp is None:
        raise ultimo

    texto = (resp.text or "").strip()
    if not texto or "SIN_INFO" in texto:
        return {"respuesta": random.choice(SIN_INFO), "fuentes": []}
    return {"respuesta": d["nota"] + texto, "fuentes": d["fuentes"], "sugerencias": d["sugerencias"]}


def responder_stream(pregunta: str, historial):
    """Genera eventos: {"t": texto} ... {"reemplazo": texto} ... {"fuentes": [...]}."""
    directo, d = _preparar(pregunta, historial)
    if directo:
        yield {"t": directo["respuesta"]}
        yield {"fuentes": []}
        if directo.get("sugerencias"):
            yield {"sugerencias": directo["sugerencias"]}
        return

    if d["nota"]:
        yield {"t": d["nota"]}

    ultimo = None
    for ronda in range(2):
        for modelo, cfg in _intentos(d["sistema"]):
            t0 = time.perf_counter()
            buf, decidido, primero, emitido = "", False, True, False
            try:
                for chunk in client().models.generate_content_stream(
                    model=modelo, contents=d["contenidos"], config=cfg,
                ):
                    t = chunk.text or ""
                    if not t:
                        continue
                    if primero:
                        log.info("TIEMPO %s primer_texto=%.2fs", modelo, time.perf_counter() - t0)
                        primero = False
                    if decidido:
                        yield {"t": t}
                        continue
                    buf += t
                    if len(buf.strip()) >= 9:  # ya sabemos si empieza con SIN_INFO
                        if buf.strip().startswith("SIN_INFO"):
                            yield {"reemplazo": random.choice(SIN_INFO)}
                            yield {"fuentes": []}
                            return
                        decidido = emitido = True
                        yield {"t": buf}

                if not decidido:  # respuesta muy corta
                    if not buf.strip() or "SIN_INFO" in buf:
                        yield {"reemplazo": random.choice(SIN_INFO)}
                        yield {"fuentes": []}
                        return
                    yield {"t": buf}
                log.info("TIEMPO %s llm_total=%.2fs", modelo, time.perf_counter() - t0)
                yield {"fuentes": d["fuentes"]}
                if d["sugerencias"]:
                    yield {"sugerencias": d["sugerencias"]}
                return
            except Exception as e:
                if emitido:  # ya se mostró texto: no se puede cambiar de modelo a mitad
                    raise
                ultimo = e
                log.warning("Modelo %s falló (%s). Pruebo con el siguiente.", modelo, str(e)[:120])
        time.sleep(1.5)
    raise ultimo


# ---------- Práctica / simulacro (respaldo si no hay banco) ----------
def generar_quiz(n: int, tema: str | None = None) -> list[dict]:
    n = max(1, min(n, config.QUIZ_MAX))

    if tema:
        material = recuperar(tema)
    else:
        datos = coleccion().get(include=["documents", "metadatas"])
        pool = [
            {"texto": d, "articulo": m.get("articulo", "?"), "fuente": m.get("fuente", "?"),
             "pagina": int(m.get("pagina", 0))}
            for d, m in zip(datos["documents"], datos["metadatas"])
            if len(d) > 300 and m.get("articulo") != "Preámbulo"
        ]
        material = random.sample(pool, min(n, len(pool)))

    if not material:
        raise LookupError("No encontré material para ese tema.")

    bloques = "\n\n".join(
        f"[{m['articulo']}, pág. {m['pagina']}]\n{m['texto']}" for m in material
    )
    prompt = (
        f"Genera {n} preguntas de opción múltiple tipo examen de reglas de tránsito, "
        "basadas SOLO en los fragmentos dados. Usa fragmentos distintos cuando sea posible.\n"
        "Cada pregunta: 4 opciones plausibles, solo una correcta, explicación breve, seria y precisa.\n"
        'Devuelve SOLO un arreglo JSON con objetos de esta forma: '
        '{"pregunta": str, "opciones": [str, str, str, str], "correcta": 0-3, '
        '"explicacion": str, "articulo": "etiqueta exacta del fragmento, ej. Artículo 50"}.\n\n'
        f"FRAGMENTOS:\n{bloques}"
    )

    resp, ultimo = None, None
    for ronda in range(2):
        for modelo in modelos_generacion():
            try:
                resp = client().models.generate_content(
                    model=modelo,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.7, response_mime_type="application/json"
                    ),
                )
                break
            except Exception as e:
                ultimo = e
                log.warning("Modelo %s falló (%s). Pruebo con el siguiente.", modelo, str(e)[:120])
        if resp is not None:
            break
        time.sleep(1.5)
    if resp is None:
        raise ultimo

    try:
        datos = json.loads(resp.text or "[]")
    except json.JSONDecodeError as e:
        raise RuntimeError("El modelo devolvió un formato inválido.") from e
    if isinstance(datos, dict):
        datos = datos.get("preguntas", [])

    por_articulo = {m["articulo"]: m for m in material}
    preguntas = []
    for item in datos:
        try:
            ops, idx = list(item["opciones"]), int(item["correcta"])
            if len(ops) != 4 or not 0 <= idx < 4:
                continue
            correcta_txt = ops[idx]
            random.shuffle(ops)  # el modelo suele sesgar la posición de la correcta
            src = por_articulo.get(item.get("articulo"), material[0])
            preguntas.append({
                "pregunta": str(item["pregunta"]), "opciones": [str(o) for o in ops],
                "correcta": ops.index(correcta_txt), "explicacion": str(item["explicacion"]),
                "articulo": src["articulo"], "fuente": src["fuente"], "pagina": src["pagina"],
                "fragmento": src["texto"][:400] + ("…" if len(src["texto"]) > 400 else ""),
                "tema": "",
            })
        except (KeyError, TypeError, ValueError):
            continue
    if not preguntas:
        raise RuntimeError("No se pudieron generar preguntas válidas.")
    return preguntas[:n]