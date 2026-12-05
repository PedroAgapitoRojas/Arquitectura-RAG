"""Muestra qué artículos recupera cada tema de la ruta. Uso: python -m eval.rutas"""
from app import rag

for m in rag.RUTA:
    frags = rag.recuperar(m["consulta"], max_dist=1.0)
    print(f"\n{m['titulo']}")
    for f in frags:
        print(f"  {f['distancia']:.3f} | {f['articulo']} | pág. {f['pagina']}")
        