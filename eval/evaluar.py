"""Evalúa el RAG: ¿cita el artículo correcto? ¿rechaza lo que está fuera de tema?
Uso: python -m eval.evaluar"""
import json
import time
from datetime import date
from pathlib import Path

from app import config, rag

BASE = Path(__file__).parent


def main():
    casos = json.loads((BASE / "preguntas.json").read_text(encoding="utf-8"))
    filas = []
    n_art = ok_art = ok_primero = n_rech = ok_rech = 0

    for c in casos:
        esperado = c.get("articulo_esperado")
        if esperado == "COMPLETAR":
            print("Falta completar:", c["pregunta"])
            continue
        try:
            r = rag.responder(c["pregunta"], [])
        except Exception as e:
            print("Error en:", c["pregunta"], "->", e)
            continue
        citados = [rag.normalizar(f["articulo"]) for f in r["fuentes"]]

        if esperado is None:
            n_rech += 1
            acierto = not citados
            ok_rech += acierto
            fila = ("Fuera de tema", c["pregunta"], "(rechazar)", "OK" if acierto else "FALLA", "-")
        else:
            lista = esperado if isinstance(esperado, list) else [esperado]
            normalizados = [rag.normalizar(e) for e in lista]
            n_art += 1
            acierto = any(e in citados for e in normalizados)
            primero = bool(citados) and citados[0] in normalizados
            ok_art += acierto
            ok_primero += primero
            fila = ("Reglamento", c["pregunta"], ", ".join(lista),
                    "OK" if acierto else "FALLA", "sí" if primero else "no")
        filas.append(fila)
        time.sleep(2)  # cuidar el límite del plan gratuito

    lineas = [
        f"# Resultados de evaluación ({date.today()})",
        f"Modelo: `{config.GENERATION_MODEL}` · TOP_K={config.TOP_K} · MAX_DISTANCE={config.MAX_DISTANCE}",
        "",
        f"- Artículo esperado entre las fuentes citadas: **{ok_art}/{n_art}**",
        f"- Artículo esperado como primera fuente: **{ok_primero}/{n_art}**",
        f"- Preguntas fuera de tema rechazadas: **{ok_rech}/{n_rech}**",
        "",
        "| Tipo | Pregunta | Esperado | Citado | Primero |",
        "|---|---|---|---|---|",
    ] + [f"| {' | '.join(f)} |" for f in filas]

    texto = "\n".join(lineas)
    (BASE / "resultados.md").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()