from google import genai
from google.genai import types
from app import config
import chromadb

print("Clave cargada:", bool(config.GOOGLE_API_KEY))

try:
    db = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    print("Fragmentos en la base:", db.get_collection(config.COLLECTION_NAME).count())
except Exception as ex:
    print("BASE FALLA:", ex)

c = genai.Client(api_key=config.GOOGLE_API_KEY)

try:
    e = c.models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents="hola",
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=config.EMBEDDING_DIM,
        ),
    )
    print("EMBEDDING OK, dimensión:", len(e.embeddings[0].values))
except Exception as ex:
    print("EMBEDDING FALLA:", ex)

try:
    r = c.models.generate_content(model=config.GENERATION_MODEL, contents="Di hola en una palabra")
    print("GENERACION OK:", r.text)
except Exception as ex:
    print("GENERACION FALLA:", ex)