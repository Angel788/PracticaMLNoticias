# Modelos de Etapa III

- `bge-small-en-v1.5/`: modelo de recuperación de Task A (S01/S02), sin fine-tuning.
- `scibert_ft1/`: checkpoint de SciBERT seleccionado en dev (mejor época 3).
- `corpus_embeddings.npy`, `corpus_doc_ids.json`: embeddings L2 del abstract de los 500
  documentos, listos para la búsqueda de una interfaz.
- `metadata.json`: revisión, hiperparámetros, métricas y SHA-256.

## Uso desde una interfaz

```python
from src.etapa3.inference import Classifier, Retriever

clf = Classifier()
clf.predict("A new method for long video understanding with vision-language models.")

ret = Retriever()
ret.search("making neural networks smaller and faster", k=5)
```

## Aclaración

El test del informe (macro-F1 0.8669) se hizo con un **refit train+dev** de la misma
configuración. El checkpoint guardado es el de **dev**, cuyo test medido es 0.8539.
Para regenerar el refit exacto hace falta volver a entrenar `finalize_ft.py`.

Los modelos grandes no se versionan en git; los embeddings y la metadata sí.
