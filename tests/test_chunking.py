from scripts.ingest import limpiar, partir_largo, generar_chunks
from app import config


def test_limpiar_quita_nulos_y_espacios_repetidos():
    assert limpiar("a\x00  b\n\n\n\nc") == "a b\n\nc"


def test_partir_largo_respeta_el_maximo():
    texto = "Oración de prueba número uno. " * 200
    partes = partir_largo(texto)
    assert len(partes) > 1
    assert all(len(p) <= config.CHUNK_MAX_CHARS for p in partes)


def test_generar_chunks_detecta_articulos_entre_comillas(tmp_path):
    ruta = tmp_path / "reg.txt"
    ruta.write_text(
        "REGLAMENTO DE PRUEBA con un texto introductorio suficientemente largo.\n\n"
        "Artículo 90.- Reglas generales para el conductor.\nLos conductores deben circular con cuidado y prevención.\n"
        "\"Artículo 91.- Documentación requerida\nEl conductor debe portar su licencia de conducir vigente.\n",
        encoding="utf-8",
    )
    etiquetas = [c["meta"]["articulo"] for c in generar_chunks(ruta)]
    assert etiquetas == ["Preámbulo", "Artículo 90", "Artículo 91"]