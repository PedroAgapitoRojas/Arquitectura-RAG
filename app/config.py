from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

RAW_DIR = BASE_DIR / "data" / "raw"
CHROMA_DIR = BASE_DIR / "data" / "chroma"
FRONTEND_DIR = BASE_DIR / "frontend"
COLLECTION_NAME = "reglamento_transito"

# Verifica en la documentación de Google AI que estos modelos sigan vigentes.
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
GENERATION_MODEL = "gemini-3.5-flash-lite"
GENERATION_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]  # orden de intento
CHUNK_MAX_CHARS = 1500
CHUNK_OVERLAP = 200
TOP_K = 5

# Distancia coseno máxima para considerar un fragmento relevante.
# Si rechaza preguntas válidas, súbela (0.7). Si responde cosas fuera de tema, bájala (0.5).
MAX_DISTANCE = 0.40
HISTORY_TURNS = 6
QUIZ_MAX = 10
# Umbral más flexible solo para las lecciones de la ruta (temas fijos, no preguntas libres)
LESSON_MAX_DISTANCE = 0.50