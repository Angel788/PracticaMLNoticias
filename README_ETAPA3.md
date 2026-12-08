# Etapa III · ejecución local

Entorno CPU (sin GPU). Modelos fijados por revisión:

- `BAAI/bge-small-en-v1.5` · `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- `allenai/scibert_scivocab_uncased` · `24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1`

## Instalación

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-etapa3.txt
```

La caché de Hugging Face se guarda en `.cache/huggingface` porque el `HOME` del entorno
es de solo lectura.

## Task A

```bash
.venv/bin/python -m src.etapa3.semantic --smoke          # adaptador: debe dar 0.4230
.venv/bin/python -m src.etapa3.semantic --configs S01,S02,B01
.venv/bin/python -m src.etapa3.compare
```

Salidas en `results/etapa3/`:

- `semantic_rankings_<ID>.tsv`
- `semantic_per_query_<ID>.tsv`
- `semantic_metrics_<ID>.tsv`
- `semantic_unjudged_<ID>.tsv`
- `semantic_error_cases_<ID>.tsv`
- `semantic_truncation.tsv`
- `comparison_task_a.tsv`, `stats_task_a.json`

## Task B

```bash
.venv/bin/python -m src.etapa3.finetune --configs FT-1,FT-2
```

La guardia `results/etapa3/test_evaluated.json` impide evaluar test dos veces.
Salidas: `ft_experiments.tsv`, `ft_predictions.tsv`, `ft_metrics.tsv`,
`ft_per_class.tsv`, `ft_truncation.tsv`, `ft_training_metadata.json` y la matriz de confusión.

## Notebook

Para completar FT-2 en GPU sin tocar test, sigue
[`COLAB_ETAPA3.md`](COLAB_ETAPA3.md).

El recorrido completo, con tablas, figuras y explicaciones, está en
[`notebooks/10_etapa3_completo.ipynb`](notebooks/10_etapa3_completo.ipynb).

## Modelos guardados

- `models/etapa3/bge-small-en-v1.5/` (134 MB): modelo exacto de Task A.
- `models/etapa3/scibert_ft1/` (440 MB): checkpoint de SciBERT seleccionado en dev.
- `models/etapa3/metadata.json`: revisión, hiperparámetros, métricas y SHA-256.

No se versionan en git por tamaño; `metadata.json` y el README sí.

## Uso en una interfaz gráfica

```python
from src.etapa3.inference import Classifier, Retriever

clf = Classifier()          # SciBERT guardado en models/etapa3/scibert_ft1
ret = Retriever()           # BGE + embeddings del corpus

clf.predict("A new method for long video understanding with vision-language models.")
ret.search("video generation with diffusion models", k=5)
```

Los embeddings del corpus están en `models/etapa3/corpus_embeddings.npy` (500 × 384),
así que la búsqueda no tiene que recodificar los 500 abstracts al abrir la interfaz.

## Estado

- Task A: S01, S02 y B01 ejecutados; comparación y Wilcoxon listos.
- Task B: FT-1 terminó y se evaluó en test una vez. FT-2 no se completó por costo de CPU
  (queda pendiente para GPU/Colab).
- Guardia de test: `results/etapa3/test_evaluated.json`.
