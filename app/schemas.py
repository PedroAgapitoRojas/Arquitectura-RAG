from typing import Literal
from pydantic import BaseModel, Field


class Turno(BaseModel):
    rol: Literal["user", "model"]
    contenido: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    pregunta: str = Field(min_length=1, max_length=500)
    historial: list[Turno] = Field(default_factory=list, max_length=20)


class Fuente(BaseModel):
    articulo: str
    fuente: str
    pagina: int
    fragmento: str


class Sugerencia(BaseModel):
    texto: str
    tipo: Literal["pregunta", "practicar"] = "pregunta"
    tema: str | None = None


class ChatResponse(BaseModel):
    respuesta: str
    fuentes: list[Fuente] = Field(default_factory=list)
    sugerencias: list[Sugerencia] = Field(default_factory=list)


class Pregunta(BaseModel):
    pregunta: str
    opciones: list[str]
    correcta: int
    explicacion: str
    articulo: str
    fuente: str
    pagina: int
    fragmento: str = ""
    tema: str = ""


class QuizResponse(BaseModel):
    preguntas: list[Pregunta]