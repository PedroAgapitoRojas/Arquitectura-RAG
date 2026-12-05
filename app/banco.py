"""Banco de preguntas prearmado: lee data/banco.json, sin llamar a Google."""
import json
import random
from pathlib import Path

from app.rag import normalizar

RUTA = Path(__file__).resolve().parent.parent / "data" / "banco.json"
_cache = None


def _cargar() -> dict:
    global _cache
    if _cache is None:
        if RUTA.exists():
            _cache = json.loads(RUTA.read_text(encoding="utf-8"))
        else:
            _cache = {"temas": {}}
    return _cache


def disponible() -> bool:
    return any(t.get("preguntas") for t in _cargar()["temas"].values())


def listar_temas() -> list[dict]:
    return [
        {"id": tid, "titulo": t["titulo"], "total": len(t["preguntas"])}
        for tid, t in _cargar()["temas"].items()
    ]


def _buscar_tema(texto: str) -> str | None:
    """Acepta el id del tema o texto libre ("velocidad", "luces")."""
    temas = _cargar()["temas"]
    if texto in temas:
        return texto
    n = normalizar(texto)
    if not n:
        return None
    for tid, t in temas.items():
        if n in normalizar(t["titulo"]) or any(n == p or n in p or p in n for p in t.get("palabras", [])):
            return tid
    return None


def quiz(n: int, tema: str | None = None) -> list[dict]:
    """Devuelve hasta n preguntas del banco. Lista vacía si no hay material para ese tema."""
    temas = _cargar()["temas"]
    if tema:
        tid = _buscar_tema(tema)
        if not tid:
            return []
        pool = list(temas[tid]["preguntas"])
    else:
        pool = [p for t in temas.values() for p in t["preguntas"]]
    if not pool:
        return []

    elegidas = random.sample(pool, min(n, len(pool)))
    salida = []
    for p in elegidas:
        ops = list(p["opciones"])
        correcta_txt = ops[p["correcta"]]
        random.shuffle(ops)  # varía el orden en cada uso
        salida.append({**p, "opciones": ops, "correcta": ops.index(correcta_txt)})
    return salida