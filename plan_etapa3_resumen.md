# Etapa III: plan abreviado

Detalle completo en `plan_etapa3.md`.

## 0. Preparación

- [ ] Congelar el benchmark: `git tag benchmark-v2` y registrar el hash de `qrels.tsv`
- [ ] Baseline oficial auditado: **abstract · unigram · binary = 0.4230** y **title · unigram · tfidf = 0.3767**. No usar `metrics_summary.tsv` (0.3913, otra configuración)
- [ ] Crear la rama `etapa3`
- [ ] Fijar `sentence-transformers`, `transformers`, `torch`, versión/revisión de BGE y semilla en `requirements-etapa3.txt`
- [ ] Verificar tokens de los 500 abstracts y de `title + abstract`: máximo, p95 y cuántos superan 512
- [ ] Abrir Colab con GPU T4 y conectarlo con `colab-mcp`

## 1. Tarea A: recuperación semántica

| Paso | Especificación |
|---|---|
| Modelo | `BAAI/bge-small-en-v1.5` (384 dim, 512 tokens, revisión fija). Es baseline **general** de recuperación: no se requiere un modelo científico |
| Documentos | `abstract` (S01), `title` (S02), `title + ". " + abstract` (S03, opcional) |
| Consultas | 15, con prefijo `"Represent this sentence for searching relevant passages: "` |
| Preprocesamiento | Ninguno: texto crudo. BGE se preentrenó con texto natural; normalizar mezclaría dos cambios |
| Similitud | Coseno sobre embeddings normalizados en L2 (`normalize_embeddings=True`; coseno = producto punto) |
| Ranking | Top-10 por consulta; empates por `document_id` |
| Evaluación | Funciones `query_metrics`/`summarize` de `src/evaluate.py` vía adaptador; **no** el CLI, porque reejecuta el VSM y busca `benchmark-v1` |
| Métricas | P@10, R@10, F1@10, MRR, nDCG@10; total, por dificultad y por consulta |
| Variantes | S02 contra 0.3767; S03 descriptiva; S04 con Specter2 solo como mejora opcional de dominio |
| Baseline | nDCG@10 **0.4230** total y **0.159** en difíciles |
| Controles | **B01** (VSM sobre texto crudo) obligatorio; S01-N2 y S01-sin-prefix opcionales |
| Incertidumbre | Wilcoxon pareado + diferencia media + IC bootstrap 95 % + conteo mejora/igual/empeora (±5 pp) |

- [ ] S01 (abstract)
- [ ] S02 (título)
- [ ] B01: VSM abstract · unigram · binary sobre texto crudo
- [ ] Comparación S01 vs. 0.4230 y S02 vs. 0.3767, por dificultad y por consulta
- [ ] Wilcoxon + IC bootstrap + conteo de consultas
- [ ] `semantic_unjudged.tsv` y `semantic_error_cases.tsv`

## 2. Tarea B: fine-tuning

| Paso | Especificación |
|---|---|
| Modelo | `allenai/scibert_scivocab_uncased`, 4 clases |
| Datos | `data/etapa2/labeled_documents.tsv`, splits 350 / 75 / 75 |
| FT-1 | lr 2e-5, max_len 256, batch 8, 4 épocas |
| FT-2 | lr 5e-5, max_len 512, batch 4×2, 4 épocas |
| Selección | Mejor macro-F1 en dev |
| Modelo final | La elegida se reentrena con train+dev durante su mejor época, igual que C02 |
| Test | Una sola vez: accuracy, macro-P/R/F1, F1 por clase, matriz de confusión |
| Baseline | C02 LogisticRegression: macro-F1 0.761 (cs.CL 0.579) |

- [ ] FT-1
- [ ] FT-2
- [ ] Reentrenar la elegida con train+dev
- [ ] Evaluación en test
- [ ] Comparación con C02: métricas, F1 por clase, matrices, acuerdo por documento y McNemar
- [ ] Mínimo 5 casos de clasificación
- [ ] Tabla Etapa II vs III

## 3. Comparación y errores

- [ ] Diferencias en puntos porcentuales (A y B)
- [ ] 3 consultas: una mejora, una igual y una empeora
- [ ] Documentos de test que el baseline falla y el Transformer acierta, y al revés
- [ ] Diapositiva de errores con IDs y salidas reales

## 4. Entregables

- `results/etapa3/`: rankings, métricas, predicciones, matrices de confusión, `semantic_unjudged.tsv`, `semantic_error_cases.tsv`, `semantic_timings.tsv` y `semantic_metadata.json`
- `requirements-etapa3.txt` con versiones, semilla y revisión del modelo
- Presentación de 20 minutos (`mmp.pdf`)

## 5. Decisiones y por qué, en corto

| Decisión | Por qué |
|---|---|
| BGE-small | Entrenado para recuperación, 384 dim, 512 tokens, corre en CPU/GPU pequeña. Es el baseline general; no es requisito un modelo científico |
| Texto crudo | Es lo que vio el modelo; normalizar mezcla representación y preprocesamiento |
| Prefijo solo en consulta | Búsqueda asimétrica; BGE v1.5 se entrenó así |
| L2 + coseno | Evita que la longitud del abstract domine el ranking |
| Adaptador de evaluación | `evaluate.py` ejecuta el VSM; sus funciones sí evalúan rankings externos |
| Baseline 0.4230 | Es la fila correcta de `metrics_all_configs.tsv`; 0.3913 es otra configuración |
| Chequeo de tokens | 326 palabras no garantizan 326 tokens; S03 es el más propenso a truncarse |
| Controles B01/S01-N2/S01-sin-prefix | Separan normalización, representación y prefijo; sin ellos no se puede atribuir todo a BGE |
| Wilcoxon + bootstrap | Con 15 consultas, p-valor solo no basta; hace falta tamaño e incertidumbre |
| Unjudged y errores | Los qrels son léxicos; hay que medir el sesgo y no tocar el benchmark congelado |

## 6. Para la presentación

**Frase de defensa:** “El requisito pide identificar un modelo preentrenado, no uno del dominio. Elegimos BGE-small como baseline de recuperación general para aislar el efecto Transformer frente al VSM; Specter2 y SciBERT son mejora propuesta y Task B, no requisitos.”

- **SciBERT** no va en Task A: es MLM, no recuperación; se usa en Task B.
- **Specter2** sería una mejora de dominio (S04 opcional); cambiaría dominio y arquitectura a la vez.
- **BGE-large** añade costo sin hipótesis clara para 500 documentos.
- No afirmar que BGE-small sea el mejor modelo para artículos científicos; es un baseline representativo.
