# Modelos de Etapa III

- `bge-small-en-v1.5/`: modelo de recuperación usado en Task A (S01/S02), sin fine-tuning.
- `scibert_ft1/`: checkpoint de SciBERT seleccionado en dev (mejor época 3). El test reportado
  se hizo con un refit train+dev de la misma configuración; este artefacto es el checkpoint de dev.
- `metadata.json`: revisión, hiperparámetros, métricas y SHA-256.

Los modelos no se versionan en git por tamaño; se regeneran con `requirements-etapa3.txt`.
