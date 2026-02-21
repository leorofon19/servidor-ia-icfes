from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
import json
import random

# ==========================
# CONFIGURACIÓN APP
# ==========================

app = FastAPI()

print("Cargando modelo IA...")
generator = pipeline(
    "text-generation",
    model="mistralai/Mistral-7B-Instruct-v0.2",
    max_new_tokens=500
)
print("Modelo cargado ✅")

# ==========================
# MODELO DE DATOS
# ==========================

class Solicitud(BaseModel):
    tema: str
    nivel: str
    cantidad: int


# ==========================
# HISTORIAL (evitar repetición)
# ==========================

historial_preguntas = []


# ==========================
# PROMPT PROFESIONAL
# ==========================

def construir_prompt(data, historial):

    historial_texto = "\n".join(historial[-5:])

    prompt = f"""
Actúa como un experto en evaluación educativa tipo ICFES.

Crea UNA pregunta de opción múltiple de alta calidad.

REGLAS:
- Evalúa razonamiento, no memoria.
- Usa contexto realista.
- Las opciones deben ser diferentes.
- Solo una opción correcta.
- Las incorrectas deben ser creíbles.
- No repitas preguntas similares a estas:
{historial_texto}

Tema: {data.tema}
Nivel: {data.nivel}

DEVUELVE SOLO JSON válido:

{{
"pregunta": "...",
"opciones": {{
"A": "...",
"B": "...",
"C": "...",
"D": "..."
}},
"respuesta_correcta": "A",
"explicacion": "..."
}}
"""

    return prompt


# ==========================
# VALIDAR PREGUNTA
# ==========================

def validar_pregunta(p):

    if "pregunta" not in p:
        return False

    if "opciones" not in p:
        return False

    if len(p["opciones"]) != 4:
        return False

    if p["respuesta_correcta"] not in ["A","B","C","D"]:
        return False

    return True


# ==========================
# GENERAR UNA PREGUNTA
# ==========================

def crear_pregunta_icfes(data):

    prompt = construir_prompt(data, historial_preguntas)

    resultado = generator(
        prompt,
        temperature=0.9,
        top_p=0.95,
        do_sample=True
    )

    texto = resultado[0]["generated_text"]

    # intentar extraer JSON
    try:
        inicio = texto.index("{")
        fin = texto.rindex("}") + 1
        json_texto = texto[inicio:fin]

        pregunta = json.loads(json_texto)

        if validar_pregunta(pregunta):
            historial_preguntas.append(pregunta["pregunta"])
            return pregunta

    except:
        pass

    # si falla → pregunta fallback
    return {
        "pregunta": "No se pudo generar correctamente. Intenta nuevamente.",
        "opciones": {
            "A": "Reintentar",
            "B": "Reintentar",
            "C": "Reintentar",
            "D": "Reintentar"
        },
        "respuesta_correcta": "A",
        "explicacion": "Error de generación."
    }


# ==========================
# ENDPOINT API
# ==========================

@app.post("/generar")
def generar(data: Solicitud):

    preguntas = []

    for _ in range(data.cantidad):
        preguntas.append(crear_pregunta_icfes(data))

    return {"preguntas": preguntas}
    