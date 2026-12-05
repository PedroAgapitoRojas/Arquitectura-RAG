# 🚗 Instructor de Tránsito RAG

Asistente web que responde consultas sobre el **Reglamento Nacional de Tránsito del Perú** citando el **artículo y la página** de donde sale la respuesta, y que **se abstiene de responder** cuando el texto cargado no tiene sustento. Incluye tres modos: **consulta**, **práctica** (preguntas tipo examen de brevete con corrección inmediata) y **simulacro** (10 preguntas con puntaje y repaso de errores).

![Captura del chat](docs/screenshots/chat.png)
![Captura del chat](docs/screenshots/Escuchando_Citado.png)
![Captura del chat](docs/screenshots/Simulacros.png)
![Captura del chat](docs/screenshots/Aprendizaje.png)

> ⚠️ **Aviso:** herramienta informativa y educativa. Responde con base en el texto cargado (descargado el [COMPLETAR: fecha]), que puede no reflejar la norma vigente. No reemplaza asesoría legal. No la uses mientras conduces.

## Qué lo diferencia de un chat genérico

- **Cada respuesta cita su fuente** (artículo, documento, página) y muestra el fragmento usado.
- **Rechaza lo que no está en el texto** en vez de inventar. El rechazo se decide con un umbral de distancia vectorial, antes de llamar al modelo.
- **Tiene evaluación y pruebas automáticas**, no solo una demo que "parece funcionar".
- **Tono cercano y peruano** en saludos y rechazos; en multas y sanciones responde serio y preciso.

## Cómo funciona

```mermaid
flowchart LR
    A[PDF del reglamento] --> B["ingest.py: limpieza y chunking por artículo"]
    B --> C[Embeddings Gemini]
    C --> D[(ChromaDB)]
    E[Pregunta del usuario] --> F["FastAPI /api/chat"]
    F --> G[Embedding de la pregunta]
    G --> D
    D --> H{"¿Algún fragmento\nbajo el umbral?"}
    H -- No --> I[Rechazo: sin sustento]
    H -- Sí --> J["Gemini con prompt restrictivo"]
    J --> K[Respuesta + fuentes citadas]
```

## Decisiones de diseño

- **Chunking por artículo.** Un artículo es la unidad natural de una norma. Cada fragmento guarda `fuente`, `página` y `artículo`; los artículos muy largos se parten con solapamiento.
- **Anti-alucinación en dos capas:** (1) umbral de distancia coseno, calibrado con datos: si ningún fragmento es relevante, no se llama al modelo; (2) prompt que obliga a responder solo con el contexto recuperado y a citar el artículo.
- **Embeddings asimétricos:** `RETRIEVAL_DOCUMENT` al indexar y `RETRIEVAL_QUERY` al consultar.
- **Ingesta idempotente:** `upsert` con IDs estables.
- **Respuestas fijas** para saludos, despedidas y rechazos (no gastan cuota de API).
- **Seguridad básica:** la clave vive solo en `.env` (fuera de Git) y nunca llega al navegador; el frontend escribe con `textContent` para evitar inyección de HTML; las entradas tienen longitud máxima.

## Stack

Python 3.11 · FastAPI · Uvicorn · ChromaDB · Google Gemini (`google-genai`) · HTML + Tailwind + JavaScript vanilla · pytest

## Cómo ejecutarlo

### 1. Preparar el entorno

```bat
git clone https://github.com/[COMPLETAR: usuario]/[COMPLETAR: repo].git
cd [COMPLETAR: repo]
conda env create -f environment.yml
conda activate rag-normativa
copy .env.example .env
```

Edita `.env` con tu clave de Gemini (se crea gratis en https://aistudio.google.com/apikey):

```
GOOGLE_API_KEY=tu_clave
GENERATION_MODEL=gemini-3.5-flash-lite
```

### 2. Cargar el reglamento

El PDF usado está en `data/raw/reglamento.pdf` (fuente: [COMPLETAR: enlace oficial], descargado el [COMPLETAR: fecha]). Para construir la base vectorial:

```bat
python -m scripts.ingest
```

### 3. Iniciar la aplicación

```bat
uvicorn app.main:app --reload
```

Abre http://127.0.0.1:8000 (no abras `index.html` directamente desde el explorador de archivos). Estado de la base: http://127.0.0.1:8000/api/health

### 4. Pruebas y evaluación

```bat
python -m pytest
python -m eval.evaluar
```

> Los nombres de los modelos de Gemini cambian con el tiempo. Si la generación devuelve un error 404, actualiza `GENERATION_MODEL` en `.env`.

## API

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/api/chat` | Recibe `pregunta` e `historial`; devuelve `respuesta` y `fuentes` |
| `GET` | `/api/quiz?n=10&tema=...` | Genera preguntas de opción múltiple a partir del reglamento |
| `GET` | `/api/health` | Estado del servicio y cantidad de fragmentos indexados |

## Evaluación

Conjunto de verificación de 17 casos en `eval/preguntas.json`: 14 preguntas del reglamento (3 de ellas formuladas de forma coloquial) y 3 fuera de tema. Los artículos esperados se confirmaron manualmente contra el texto del reglamento.

Resultados del 5 de diciembre de 2026 (`gemini-3.5-flash-lite`, `TOP_K=5`, `MAX_DISTANCE=0.40`):

| Métrica | Resultado |
|---|---|
| Artículo esperado entre las fuentes citadas | 14/14 |
| Artículo esperado como primera fuente | 11/14 |
| Preguntas fuera de tema rechazadas | 3/3 |

Detalle por pregunta en [`eval/resultados.md`](eval/resultados.md).

**Alcance de la medición:** el conjunto es pequeño y no es un benchmark independiente. Evalúa recuperación y citación, no la calidad del texto generado. El umbral de 0.40 se calibró con estos casos y con este documento; con otro texto o modelo de embeddings hay que recalibrarlo (`python -m eval.explorar` muestra las distancias por pregunta).

## Problemas encontrados y cómo se resolvieron

- **Artículos modificados mezclados con el anterior.** Al revisar las citas contra el texto, se vio que los artículos modificados por decretos (que empiezan con comillas, como `"Artículo 91.-`) no se detectaban y quedaban dentro del artículo previo, citándose con la etiqueta equivocada. Se corrigió la expresión regular del chunking y se agregó una prueba automática.
- **Umbral sin efecto.** Con el umbral inicial (0.6), todos los fragmentos pasaban el filtro y el rechazo dependía solo del modelo. Al medir las distancias de preguntas del reglamento (≤ 0.34) y de fuera de tema (≥ 0.45) se ajustó a 0.40.
- **Modelo retirado.** Google retiró un modelo de generación durante el desarrollo; el nombre del modelo ahora se configura por variable de entorno.

## Limitaciones conocidas

- **Tablas de infracciones y multas:** el cuadro de infracciones (Artículo 339) se extrae del PDF como texto plano y se cita como un solo artículo, por lo que las respuestas sobre montos de multas son menos precisas.
- **Vigencia:** el sistema solo conoce el texto cargado; el reglamento se modifica con el tiempo.
- **Artículos derogados:** siguen indexados y podrían aparecer como contexto.
- **Cuota:** usa la capa gratuita de la API de Gemini, con límites de peticiones.

## Hoja de ruta

- Dividir el cuadro de infracciones en un fragmento por código de infracción.
- Excluir artículos derogados durante la ingesta.
- Búsqueda híbrida (léxica + vectorial) para mejorar el orden de las fuentes.
- Modo voz y modo copiloto con *function calling* (acciones simuladas).
- Integración continua con GitHub Actions.

## Estructura del repositorio

```
├── app/            # FastAPI, lógica RAG, configuración, esquemas
├── scripts/        # ingest.py: PDF -> fragmentos -> embeddings -> ChromaDB
├── frontend/       # Interfaz web (HTML + Tailwind + JS vanilla)
├── eval/           # Preguntas, evaluación y exploración de distancias
├── tests/          # Pruebas del chunking
├── data/raw/       # Documento fuente
└── docs/           # Capturas
```

## Autor

Pedro Jaramillo Rojas Agapito · Estudiante de Ingeniería de Sistemas · [LinkedIn](https://www.linkedin.com/in/pedro-jaramillo-rojas-agapito) · [GitHub](https://github.com/PedroAgapitoRojas)

## Licencia

MIT
