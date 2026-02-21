from transformers import pipeline

# Creamos un generador de texto
generator = pipeline("text-generation", model="gpt2")

# Probamos generando texto
result = generator("Hola, IA! Cuéntame algo sobre", max_length=50)
print(result[0]['generated_text'])