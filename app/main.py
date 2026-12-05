import json
import logging

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse

from app import banco, config, rag
from app.schemas import ChatRequest, ChatResponse, QuizResponse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("api")

app = FastAPI(title="Instructor de Tránsito RAG", version="0.2.0")


def _traducir(e: Exception) -> HTTPException:
    msg = str(e)
    if isinstance(e, LookupError):
        return HTTPException(404, str(e))
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return HTTPException(429, "Muchas peticiones seguidas, espera un momento e intenta de nuevo.")
    if "503" in msg or "UNAVAILABLE" in msg:
        return HTTPException(503, "El servicio de IA está saturado en este momento. Intenta de nuevo en unos segundos.")
    if "does not exist" in msg or "not found" in msg.lower() or "Collection" in msg:
        return HTTPException(503, "La base vectorial está vacía. Ejecuta primero: python -m scripts.ingest")
    if "GOOGLE_API_KEY" in msg:
        return HTTPException(500, "Falta configurar GOOGLE_API_KEY en el archivo .env")
    log.exception("Error no controlado")
    return HTTPException(502, "No pude procesar tu consulta. Intenta de nuevo en un momento.")


@app.on_event("startup")
def calentar():
    try:
        rag.coleccion()
        rag.client()
        banco.disponible()
    except Exception:
        log.warning("No pude precalentar; se cargará en la primera consulta.")


@app.get("/api/health")
def health():
    try:
        fragmentos = rag.coleccion().count()
    except Exception:
        fragmentos = 0
    return {"status": "ok", "fragmentos": fragmentos, "banco": banco.disponible()}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        return rag.responder(req.pregunta, req.historial)
    except Exception as e:
        raise _traducir(e)


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    def gen():
        try:
            for ev in rag.responder_stream(req.pregunta, req.historial):
                yield json.dumps(ev, ensure_ascii=False) + "\n"
        except Exception as e:
            yield json.dumps({"error": _traducir(e).detail}, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/api/temas")
def temas():
    return {"temas": banco.listar_temas()}


@app.get("/api/quiz", response_model=QuizResponse)
def quiz(n: int = Query(1, ge=1, le=config.QUIZ_MAX), tema: str | None = Query(None, max_length=100)):
    try:
        preguntas = banco.quiz(n, tema)          # primero el banco: instantáneo y sin 503
        if not preguntas:
            preguntas = rag.generar_quiz(n, tema)  # respaldo: generar con la IA
        return {"preguntas": preguntas}
    except Exception as e:
        raise _traducir(e)


@app.get("/")
def index():
    return FileResponse(config.FRONTEND_DIR / "index.html")