# Plan de trabajo: Etapa III, métodos basados en Transformers

Proyecto 02 — Recuperación de artículos científicos. La Etapa III repite los problemas de las etapas I y II con modelos preentrenados y compara contra los mejores métodos tradicionales con los mismos datos, consultas, etiquetas y particiones.

---

## 1. Planteamiento del problema

| Tarea | Pregunta | Se compara contra |
|---|---|---|
| **A: recuperación semántica** | ¿Recuperan los embeddings densos mejores Top-10 que el VSM léxico, sobre todo en las consultas parafraseadas? | Mejor baseline de la Etapa I |
| **B: clasificación con fine-tuning** | ¿Clasifica un Transformer ajustado mejor la categoría primaria de arXiv que el mejor clasificador tradicional? | Mejor clasificador de la Etapa II |

No se usan LLM generativos.

---

## 2. Datos (sin cambios respecto a etapas anteriores)

| Recurso | Archivo | Contenido |
|---|---|---|
| Corpus | `data/scientific_raw_corpus.tsv` | 500 artículos de arXiv en inglés, 125 por clase (cs.CL, cs.CV, cs.IR, cs.LG), 17–30 sep 2026 |
| Consultas | `data/benchmark/queries.tsv` | 15 consultas: 5 fáciles, 5 medias, 5 difíciles |
| Relevancia | `data/benchmark/qrels.tsv` | 218 juicios graduados (0–2). **Deben congelarse con el tag `benchmark-v2` antes de correr la tarea A** |
| Etiquetas y splits | `data/etapa2/labeled_documents.tsv` | `text` = título + abstract; `label` = `primary_category`; 350 train / 75 dev / 75 test (estratificado, `random_state=0`) |

---

## 3. Tarea A: recuperación semántica

### 3.0 Decisiones y por qué

| Decisión | Por qué | Alternativa / consecuencia |
|---|---|---|
| **BGE-small-en-v1.5** | Es un *bi-encoder* entrenado para recuperación consulta–pasaje, de 384 dimensiones y 512 tokens; con 500 documentos corre en CPU/GPU pequeña y deja la GPU libre para la Tarea B. | `all-MiniLM` es genérico y corta a 256; `e5-small` es equivalente; `bge-base/large` pesan más sin ganancia clara; `specter2` necesita adaptador y está entrenado con citas. |
| **Texto crudo, sin N2** | BGE se preentrenó con texto natural: mayúsculas, puntuación, artículos y flexiones. Si se lematiza y se quitan stopwords, la entrada deja de parecerse a la que vio en entrenamiento y se mezclan dos cambios (normalización y representación). | Se pierde la comparación “todo fijo” con la Etapa I; se compensa con los controles B01 y S01-N2. |
| **Prefijo solo en la consulta** | La búsqueda es asimétrica: consulta corta contra pasaje largo. BGE v1.5 se entrenó con `Represent this sentence for searching relevant passages: ` delante de la consulta; los documentos van sin prefijo. | Poner el prefijo a los documentos desalinea el espacio; no ponerlo a la consulta pierde la instrucción para la que fue entrenado. Se comprueba con S01-sin-prefix. |
| **L2 + coseno** | Con vectores unitarios, el coseno es el producto punto y ningún documento sale favorecido por ser más largo. | Sin L2, la longitud del abstract domina el ranking. Detalle de la fórmula en el informe. |
| **Abstract como campo principal** | Es la comparación directa con el mejor baseline de la Etapa I (`abstract · unigram · binary`, 0.4230). | Título (S02) se compara con su baseline (0.3767); `title + abstract` (S03) no tiene equivalente y se reporta aparte. |
| **Tag `benchmark-v2` + hash de qrels** | Evita ajustar el método después de ver los juicios y deja una huella verificable del benchmark usado. | `src/evaluate.py` busca `benchmark-v1`; el adaptador no usa su CLI y el tag v2 queda como registro. |
| **Adaptador de evaluación** | `evaluate.py` ejecuta el VSM con `run_benchmark()` y no acepta rankings de BGE. Se importan `query_metrics` y `summarize` para evaluar los rankings densos sin modificar el archivo. | Llamar al CLI reevaluaría el VSM; no sirve para la Tarea A. |
| **Baseline auditado** | Hay dos números en el repo: `metrics_all_configs.tsv` da 0.4230 para `abstract · unigram · binary` (fila `all`) y `metrics_summary.tsv` da 0.3913, que corresponde a otra configuración. Usar el segundo compararía contra un baseline más débil. | Se fija 0.4230 (abstract) y 0.3767 (title) y se corrige o etiqueta `metrics_summary.tsv`. |
| **Chequeo de tokens** | “326 palabras” no equivale a 326 tokens: WordPiece parte términos y los abstracts con LaTeX/URLs se alargan. Si se trunca sin medirlo, S01 y sobre todo S03 pierden información. | Se tokenizan los 500 abstracts y los 500 `title + abstract`; se reporta máximo, p95 y cuántos superan 512; si hay truncamiento, se documenta. |
| **Controles B01 / S01-N2 / S01-sin-prefix** | S01 vs Etapa I cambia texto, representación y consulta a la vez. Los controles separan normalización, representación y prefijo. | B01 es prioritario; S01-N2 y S01-sin-prefix son opcionales si el tiempo alcanza. |
| **Wilcoxon + bootstrap** | Con 15 consultas, un p-valor solo no dice tamaño ni incertidumbre; una consulta puede mover el promedio. | Se reporta p, diferencia media, IC bootstrap 95 % y conteo mejora/igual/empeora con el umbral de ±5 pp. |
| **Unjudged y casos de error** | Los qrels se anotaron por palabras clave; un documento relevante no juzgado se penaliza. Hay que medir cuántos entran al Top-10 y revisar algunos a mano, sin tocar qrels. | Se reporta como limitación y observación aparte, no se agregan juicios al benchmark congelado. |
| **Versiones y revisión del modelo** | BGE, `sentence-transformers` y `torch` cambian entre versiones; sin fijar la revisión, el resultado no es reproducible. | Se registra `model revision`, versiones, dispositivo, batch y semilla en `semantic_metadata.json` y `requirements-etapa3.txt`. |

#### Qué se quitó o se movió de la versión anterior y por qué

- **La derivación completa de L2** (norma, ejemplo, tabla de “no confundir”): es material del informe, no del plan. Aquí basta con saber que se normaliza en L2 y que el coseno queda como producto punto.
- **La tabla de alternativas de modelos**: la justificación completa va al informe; el plan solo fija BGE-small y deja una línea de por qué.
- **La Tabla 1 completa de 20 filas** se conserva como plantilla de resultados; no es una decisión del plan, se llena al ejecutar y el análisis va en el informe.
- **La frase “todo lo demás queda fijo”**: era incorrecta, porque también cambian el texto y la consulta. Se reemplaza por los controles B01/S01-N2/S01-sin-prefix.
- **S03 como obligatorio**: pasa a opcional; S01 y S02 son las comparaciones directas y S03 no tiene baseline equivalente.

### Definición

| Elemento | Decisión |
|---|---|
| Modelo principal | `BAAI/bge-small-en-v1.5` (384 dim, 512 tokens máx.) |
| Campo del documento | `abstract` (S01), `title` (S02) y `title + abstract` (S03); los dos primeros, igual que en la Etapa I |
| Dimensión | 384 por vector; el corpus queda como una matriz densa de 500 × 384 |
| Longitud | Abstracts de 84 a 326 palabras (media 195). No se asume que quepan: se tokenizan los 500 y se reporta máximo, p95 y cuántos superan 512 antes de correr S01 |
| Codificación de la consulta | Prefijo `"Represent this sentence for searching relevant passages: "` + consulta; los documentos van sin prefijo |
| Similitud | Coseno (vectores normalizados en L2, producto punto) |
| Ranking | Top-10 por consulta, empates resueltos por `document_id` |
| Evaluación | Funciones de `src/evaluate.py` (`query_metrics`, `summarize`) desde el adaptador; no el CLI, porque el CLI reejecuta el VSM. Métricas: P@10, R@10, F1@10, MRR, nDCG@10, total y por dificultad |
| Preprocesamiento | Ninguno: documentos y consultas entran como texto crudo (ver abajo) |

### Longitud y truncamiento

BGE acepta 512 tokens. “326 palabras” no garantiza 326 tokens: WordPiece parte términos, y los abstracts con LaTeX, URLs o notación matemática se alargan. Antes de correr S01:

- tokenizar los 500 abstracts y los 500 `title + abstract` con el tokenizador de BGE;
- reportar máximo, percentil 95 y cuántos superan 512;
- si alguno se trunca, decidirlo y documentarlo (`truncation=True, max_length=512`); no truncar en silencio.

S03 es el más propenso a truncarse porque concatena título y abstract; por eso se mide aparte y se reporta cuántos documentos pierden texto.

### Preprocesamiento: por qué no se reutiliza la normalización de la Etapa I

En la Etapa I todo el texto pasó por `src/normalize.py` (spaCy): minúsculas, lematización, sin puntuación y sin stopwords por POS (DET, ADP, CCONJ, SCONJ, PRON, AUX). En la Etapa II esa variante es N2 y fue la seleccionada (C02). **En la Etapa III no se aplica**, ni a documentos ni a consultas:

- **El modelo se preentrenó con texto natural.** BGE aprendió sus representaciones sobre oraciones completas, con mayúsculas, puntuación, artículos y flexiones. Un texto lematizado y sin stopwords (`"propose method detect misinformation"`) no se parece a lo que vio en el entrenamiento, así que su embedding sería peor.
- **El contexto importa.** Los Transformers usan las palabras vecinas para dar significado a cada token. Las stopwords y las flexiones aportan información: `"not"`, `"without"` o `"for"` cambian el sentido de la frase, y el VSM las descartaba sin pérdida porque solo contaba términos.
- **El modelo trae su propio tokenizador.** WordPiece divide las palabras desconocidas en subpalabras (`"misinformation"` → `"mis"`, `"##information"`), así que no hace falta lematizar para que `"detecting"` y `"detection"` se acerquen: el modelo ya las relaciona.
- **Normalizar sería cambiar la entrada del modelo y no del método.** Si la Etapa III usara texto normalizado, la comparación con la Etapa I mezclaría dos cambios a la vez.

La única normalización de la Tarea A ocurre **después** de codificar: la de los vectores (L2).

### Normalización de vectores, en una línea

Los embeddings se normalizan en L2 y se comparan con coseno; con vectores unitarios, el coseno es el producto punto. Así el score depende de la dirección del texto y no de su longitud. La fórmula y el ejemplo quedan en el informe, no en el plan.

### Por qué BGE y por qué el prefijo

#### Por qué `BAAI/bge-small-en-v1.5`

1. **Está entrenado para recuperación.** La Tarea A es buscar documentos a partir de una consulta, y BGE se entrenó con pares consulta–pasaje precisamente para eso. Es de los mejores de su tamaño en la parte de recuperación del benchmark MTEB.
2. **Es un *bi-encoder*.** Codifica la consulta y cada documento por separado: los 500 abstracts se codifican una sola vez y cada consulta solo cuesta un producto de matrices.
3. **Está pensado para búsqueda asimétrica.** Las consultas son cortas (3 a 8 palabras) y los documentos son párrafos; BGE trae un prefijo de instrucción para las consultas que resuelve ese desajuste (ver abajo).
4. **Longitud manejable, pero verificada.** Acepta 512 tokens; los abstracts tienen hasta 326 palabras, pero se tokenizan antes de afirmar que no se truncan.
5. **Es pequeño y rápido.** 33M parámetros y vectores de 384 dimensiones: codifica el corpus en segundos, incluso en CPU, y deja la GPU de Colab libre para el fine-tuning de la Tarea B.
6. **El corpus está en inglés**, y BGE es un modelo para inglés; no hace falta uno multilingüe.
7. **Se usa directo con `sentence-transformers`** (`normalize_embeddings=True` y `util.cos_sim`), sin código extra. Licencia MIT.

#### Alternativas (resumen)

Se descartaron `all-MiniLM-L6-v2` (genérico y 256 tokens), `e5-small-v2` (equivalente), `bge-base/large` (más pesados sin ganancia con 500 documentos), `specter2` (entrenado con citas y necesita adaptador) y SciBERT (no es un modelo de embeddings). La tabla comparativa va en el informe; el plan solo fija BGE-small.

#### Limitación del modelo elegido

BGE es de **dominio general**, no científico, y sus datos de entrenamiento son anteriores a los artículos del corpus (septiembre de 2026). Puede representar mal términos muy recientes. Si S01 falla en consultas con jerga nueva, esta es una explicación posible (hipótesis, se verifica con los casos). Un modelo del dominio científico queda como **mejora propuesta**, no ejecutada.

#### Por qué no un modelo científico en el baseline

El enunciado (`mmp.pdf`, Stage III, Task A) pide **identificar el modelo preentrenado**, los campos del documento, la dimensión, la codificación de la consulta, la similitud coseno y el Top-10. No exige un modelo del dominio. Los *domain-specific embeddings* aparecen en **10. Proposed improvements**, no en los requisitos. Por eso BGE-small se elige como **baseline de recuperación general**, no como “el mejor modelo para artículos científicos”.

| Criterio | BGE-small | Specter2 | SciBERT | BGE-base/large |
|---|---|---|---|---|
| Entrenado para recuperación | Sí, bi-encoder consulta–pasaje | Sí, con adaptador | No: es MLM | Sí |
| Dominio | General | Científico (papers/citas) | Científico | General |
| Longitud | 512 tokens | 512 | 512 | 512 |
| Integración | `sentence-transformers` | `adapters` + formato de entrada | *mean pooling*, no ideal para retrieval | `sentence-transformers` |
| Costo con 500 documentos | Bajo | Medio | Bajo, pero débil para recuperar | Alto |
| Papel en el plan | **Baseline principal (S01)** | **Mejora propuesta S04, opcional** | **Task B (fine-tuning)** | Mejora opcional |

- **SciBERT no va en Task A** porque es un *masked language model* entrenado para clasificación/MLM, no para búsqueda asimétrica. Usarlo como embedding requeriría *mean pooling* y probablemente rendiría peor que un bi-encoder de recuperación. En el plan se usa donde sí aporta: **Task B**.
- **Specter2 no va en el baseline** porque, aunque es del dominio, requiere el paquete `adapters`, un adaptador de proximidad y un formato de entrada específico. Además cambiaría **dominio y arquitectura a la vez**, y la comparación principal quedaría contaminada. Si se ejecuta, va como **S04 opcional** y se reporta como *domain adaptation*, no como reemplazo de S01.
- **BGE-base/large no van en el baseline** porque con 500 documentos y 15 consultas el cuello de botella no es la capacidad del modelo; añaden costo y no hay una hipótesis clara de mejora. BGE-small deja la GPU libre para Task B.

**Frase para la presentación:** “El requisito pide identificar un modelo preentrenado, no uno del dominio. Elegimos BGE-small como baseline de recuperación general para aislar el efecto Transformer frente al VSM; Specter2 y SciBERT son mejora propuesta y Task B, no requisitos.”

**Si preguntan “¿por qué no un modelo científico?”:** porque respondería otra pregunta —si la adaptación al dominio ayuda— y mezclaría dominio con arquitectura. Es una mejora propuesta, no el baseline.

#### Por qué el prefijo

La búsqueda es *asimétrica*: la consulta es corta (3 a 8 palabras) y el documento es un párrafo. BGE se entrenó con la instrucción `"Represent this sentence for searching relevant passages: "` delante de las consultas, para que su embedding caiga cerca de los pasajes que la responden. Los documentos van sin prefijo, como indica el modelo.

### Flujo

```
Documentos (texto crudo) ──► BGE ──► 500 × 384 ──► L2 ─┐
                                                       ├──► coseno (producto punto) ──► Top-10 ──► src/evaluate.py ──► métricas
Consulta + prefijo ───────► BGE ──►   1 × 384 ──► L2 ─┘
```

### Cómo se reutiliza el benchmark de la Etapa I

Todo lo que define la evaluación queda igual; solo cambia el método que produce el ranking:

| Elemento | Etapa I | Etapa III |
|---|---|---|
| Corpus | 500 artículos de `scientific_raw_corpus.tsv` | Los mismos |
| Consultas | 15 de `queries.tsv` (5 fáciles, 5 medias, 5 difíciles) | Las mismas, con el mismo texto |
| Juicios de relevancia | `qrels.tsv`, 218 juicios (131 con relevancia 2, 87 con 1) | Los mismos, congelados con el tag `benchmark-v2` |
| Corte | Top-10 | Top-10 |
| Evaluación | `src/evaluate.py` | Las mismas funciones (`query_metrics`, `summarize`) vía adaptador; el CLI no sirve porque reejecuta el VSM |
| Formato del ranking | `query_id, rank, document_id, score` | El mismo |

### Evaluación: adaptador, tag y baseline

`src/evaluate.py` **no evalúa rankings externos**: `run_benchmark()` llama a `retrieve()` (VSM) y `is_frozen()` busca el tag `benchmark-v1`. Para BGE hay que usar las funciones de métricas, no el CLI:

```python
from src.evaluate import load_queries, load_qrels, query_metrics, summarize
```

El adaptador de `src/etapa3/semantic.py` debe:

1. cargar consultas y qrels;
2. recorrer los rankings de BGE y llamar `query_metrics(ranking, qrels[qid])`;
3. construir un DataFrame con `query_id`, `difficulty_level`, `query`, `n_relevant` y las cinco métricas;
4. agrupar con `summarize()` para obtener total y por dificultad.

El tag `benchmark-v2` se crea antes de ejecutar y se registra el hash de `qrels.tsv`; el adaptador no depende de `is_frozen`. Si alguien usa el CLI de `evaluate.py`, fallará porque busca `benchmark-v1`: eso se documenta para no confundirlo con un error del método.

**Baseline oficial.** Hay dos números en el repositorio y no son el mismo:

| Baseline | Fuente | nDCG@10 |
|---|---|---:|
| abstract · unigram · binary | `results/metrics_all_configs.tsv`, fila `difficulty_level=all` | **0.4230** |
| title · unigram · tfidf | misma tabla, fila `all` | **0.3767** |
| `metrics_summary.tsv` | resumen de otra configuración | 0.3913 (**no usar**) |

Se compara contra 0.4230 y 0.3767. `metrics_summary.tsv` se corrige o se etiqueta como “otra configuración” para que nadie lo tome como baseline.

### Limitación: los juicios se hicieron con búsqueda por palabras

Los qrels se anotaron buscando palabras clave, sinónimos y siglas en el corpus (`data/benchmark/notas_anotacion.md`). Un documento que nadie juzgó cuenta como no relevante. Si BGE encuentra un artículo relevante que no contiene las palabras buscadas, `evaluate.py` lo penaliza. **El protocolo favorece un poco al método léxico**, y la mejora semántica puede salir subestimada, sobre todo en las consultas difíciles.

Qué hacer:
- Contar cuántos documentos del Top-10 de S01 no tienen juicio (*unjudged*) y reportarlo por dificultad.
- Revisar a mano algunos de ellos en las consultas difíciles y decir en la presentación si eran relevantes. **No se agregan a `qrels.tsv`**: el benchmark está congelado y cambiarlo rompería la comparación con la Etapa I. Se reporta como observación aparte.

### Experimentos

| ID | Modelo | Campo | Rol |
|---|---|---|---|
| S01 | bge-small-en-v1.5 | abstract | **Principal**, comparación directa con 0.4230 |
| S02 | bge-small-en-v1.5 | title | Comparación con 0.3767 |
| S03 | bge-small-en-v1.5 | title + abstract (`title + ". " + abstract`) | Variante descriptiva, sin baseline equivalente; **opcional** |
| B01 | VSM (Etapa I) | abstract, texto **crudo** (sin N2) | Control de normalización |
| S01-N2 | bge-small-en-v1.5 | abstract N2 | Control de representación (opcional) |
| S01-sin-prefix | bge-small-en-v1.5 | abstract | Ablación del prefijo (opcional) |
| S04 | specter2 + adaptador de proximidad | abstract | Mejora propuesta de dominio (opcional); no es baseline |

### Controles: separar normalización, representación y prefijo

S01 contra la Etapa I cambia tres cosas a la vez. Para no atribuir toda la diferencia a “BGE”, se usan estos controles:

| Comparación | Qué aísla | Prioridad |
|---|---|---|
| B01 vs baseline (0.4230) | efecto de pasar de texto normalizado a texto crudo, manteniendo el VSM | Alta |
| S01 vs B01 | efecto de la representación densa frente a la binaria, con el mismo texto crudo | Alta |
| S01-N2 vs S01 | efecto de normalizar el texto antes de BGE | Opcional |
| S01-sin-prefix vs S01 | efecto del prefijo de consulta | Opcional |

Si solo hay tiempo para uno, se hace B01. La conclusión debe decir qué parte de la mejora viene de la normalización y qué parte de la representación; si no se separan, se habla de “paquete método + preprocesamiento”, no de BGE puro.

S04 no es requisito: si se ejecuta, se compara aparte y se reporta como *domain adaptation*. No sustituye a S01 ni cambia la comparación principal.

### Baselines (Etapa I)

En la Etapa I título y abstract se evaluaron por separado (12 configuraciones: 2 campos × 2 n-gramas × 3 representaciones, en `results/metrics_all_configs.tsv`). El baseline oficial es el mejor de abstract; el de título se usa para la comparación de S02.

| Campo | Mejor configuración | nDCG@10 total | nDCG@10 difíciles | Se compara con |
|---|---|---|---|---|
| abstract | unigram · binary | 0.423 | 0.159 | S01 |
| title | unigram · tfidf | 0.377 | 0.163 | S02 |

#### Detalle: abstract · unigram · binary

| Dificultad | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| 1 (fácil) | 0.600 | 0.400 | 0.480 | 0.867 | 0.526 |
| 2 (media) | 0.500 | 0.346 | 0.408 | 1.000 | 0.584 |
| 3 (difícil) | 0.180 | 0.122 | 0.145 | 0.425 | 0.159 |
| **Total** | **0.427** | **0.289** | **0.345** | **0.764** | **0.423** |

**Hipótesis:** la ganancia se concentra en las consultas difíciles (paráfrasis en lenguaje común), donde el VSM falla por no compartir vocabulario. En las fáciles el resultado puede quedar igual o empeorar.

### Salidas

- `results/etapa3/semantic_rankings_<ID>.tsv`: `query_id, rank, document_id, score`.
- `results/etapa3/semantic_metrics.tsv`: cinco métricas por configuración y dificultad, con la fila `all`.
- `results/etapa3/semantic_per_query.tsv`: métricas por consulta, para explicar ganancias y pérdidas.
- `results/etapa3/semantic_unjudged.tsv`: `query_id, difficulty_level, rank, document_id, score, unjudged` y una columna de revisión manual.
- `results/etapa3/semantic_error_cases.tsv`: `query_id, document_id, rank, score, relevancia, método, observación`.
- `results/etapa3/semantic_timings.tsv`: tiempo de codificación del corpus, de las consultas y memoria.
- `results/etapa3/semantic_metadata.json`: revisión del modelo, versiones, dispositivo, batch, tokens máximos, semilla y hash de qrels.
- `requirements-etapa3.txt` con versiones fijas.

### Qué se presenta de la Tarea A

1. **Método:** modelo, campos, 384 dimensiones, prefijo de la consulta, texto crudo, L2 + coseno, Top-10 (una diapositiva con el flujo).
2. **Reutilización del benchmark:** la tabla de arriba, en una línea por fila.
3. **Resultados:** S01 frente a abstract · unigram · binary y S02 frente a title · unigram · tfidf, con las 5 métricas en total y por dificultad, y la diferencia en puntos porcentuales absolutos. S03 en una fila aparte.
4. **Casos por consulta (mínimo 3):** una consulta que mejora, una que queda igual y una que empeora. Para cada una: la consulta, su dificultad, el nDCG@10 de cada método, los documentos que entran y salen del Top-10 con su relevancia y una explicación. Si alguno de los tres casos no ocurre, se dice explícitamente; no se inventa.
5. **Errores:** consultas con peor nDCG@10, relevantes que no entran al Top-10 y no relevantes que sí entran, con IDs y scores. Separar lo observado de las hipótesis (por ejemplo, "BGE confunde *diffusion* de imagen con difusión en grafos" es hipótesis hasta verlo en los documentos).
6. **Limitaciones:** sesgo léxico de los qrels, solo 15 consultas (una sola consulta puede mover el promedio hasta 6.7 puntos, y 5 por dificultad hasta 20), y que R@10 nunca llega a 1 porque las consultas tienen entre 11 y 15 relevantes (con 15, el máximo es 10/15 = 0.67).
7. **Mejoras propuestas (no ejecutadas):** búsqueda híbrida BM25 + BGE con *Reciprocal Rank Fusion*, re-ranking del Top-10 con un *cross-encoder* y un modelo del dominio científico (S04). Cada una con el problema que ataca y cómo se evaluaría con el mismo benchmark.
8. **Defensa del modelo (si preguntan):** BGE-small es un baseline de recuperación general, no el mejor modelo para artículos científicos. SciBERT es para Task B porque es MLM; Specter2 es una mejora propuesta de dominio, no un requisito. La comparación principal aísla el cambio de método, no la adaptación al dominio.

---

## 4. Tarea B: clasificación con fine-tuning

### Definición

| Elemento | Decisión |
|---|---|
| Checkpoint | `allenai/scibert_scivocab_uncased` (110M) |
| Entrada | `text` de `labeled_documents.tsv` (título + abstract) **crudo**, sin la normalización N2, truncado a `max_length`. El checkpoint es *uncased*, así que su tokenizador ya pasa el texto a minúsculas; no se lematiza ni se quitan stopwords, por los mismos motivos de la Tarea A |
| Objetivo | `label`, 4 clases; las categorías secundarias no se usan |
| Cabeza | `AutoModelForSequenceClassification`, `num_labels=4` |
| Semilla | `seed=0` (`transformers.set_seed`) |
| Selección | Macro-F1 en dev, entre épocas y entre configuraciones |
| Evaluación final | La configuración elegida se reentrena con train+dev (425 documentos) durante su mejor número de épocas y se evalúa **una sola vez** en test, igual que C02 (ver "Protocolo igual al de C02") |

### Por qué `allenai/scibert_scivocab_uncased`

1. **Es del dominio.** Se preentrenó con 1.14 millones de artículos científicos (Semantic Scholar, mayoría de biomedicina y una parte de computación), no con Wikipedia y libros como BERT. El corpus son abstracts de arXiv, así que el lenguaje es parecido.
2. **Tiene vocabulario propio (`scivocab`).** Su tokenizador se construyó con texto científico: términos como *convolutional* o *embedding* quedan en uno o dos tokens, en vez de partirse en muchos pedazos como en el vocabulario de BERT.
3. **Es un *encoder* tipo BERT.** Sirve para clasificar: se le pone una capa de clasificación encima y se ajusta todo con las 350 etiquetas de train. La especificación pide justamente fine-tuning supervisado.
4. **Tamaño manejable.** 110M parámetros: cada configuración entrena en pocos minutos en la T4 de Colab.
5. **Versión *uncased*.** Pasa el texto a minúsculas, igual que la normalización de la Etapa II. Con 350 ejemplos no hay datos suficientes para que distinguir mayúsculas aporte algo.

#### Alternativas descartadas

| Modelo | Por qué no |
|---|---|
| `bert-base-uncased` | Mismo tamaño, pero preentrenado con texto general (Wikipedia y libros); vocabulario no científico |
| `roberta-base` | Mejor preentrenamiento que BERT, pero también de dominio general |
| `microsoft/deberta-v3-base` | Suele dar los mejores resultados en clasificación, pero es más lento y sensible a hiperparámetros; con 350 ejemplos y 2 configuraciones no hay margen para ajustarlo |
| `distilbert-base-uncased` | Más rápido, pero general y algo peor; la velocidad no es un problema con 500 documentos |
| `BAAI/bge-small-en-v1.5` (el de la Tarea A) | Es un modelo de embeddings para recuperación. Se podría clasificar sobre sus vectores, pero eso no es el fine-tuning que pide la especificación |

#### Limitación

SciBERT se preentrenó con artículos **anteriores a 2019**. No vio el vocabulario de LLM, RAG, difusión o agentes que domina el corpus de 2026, y puede partir esos términos en subpalabras poco informativas. Además, su parte de computación es minoritaria frente a la biomédica. Es una hipótesis para explicar errores, no un hecho; un modelo científico más reciente queda como mejora propuesta.

### Qué aporta el modelo preentrenado

| Parte | Origen | Qué hace |
|---|---|---|
| Tokenizador (`scivocab`) | Preentrenado, fijo | Divide el texto en subpalabras del vocabulario científico |
| Encoder (12 capas Transformer) | **Preentrenado** con artículos científicos; se ajusta en el fine-tuning | Produce una representación contextual del texto; ya "sabe" inglés científico antes de ver las etiquetas |
| Capa de clasificación (768 → 4) | **Nueva**, pesos aleatorios | Convierte la representación del token `[CLS]` en las 4 clases |

Sin preentrenamiento, 350 ejemplos no alcanzan para entrenar 110M parámetros desde cero. El fine-tuning solo tiene que adaptar un modelo que ya entiende el lenguaje. Esa es la contribución del modelo preentrenado frente a C02, que aprende todo (qué palabras importan y cuánto) a partir de las 350 etiquetas.

### Flujo

```
título + abstract (crudo)
        │
        ▼
Tokenizador SciBERT (minúsculas, subpalabras, [CLS] ... [SEP], trunca a max_length)
        │
        ▼
Encoder SciBERT, 12 capas (preentrenado, se ajusta)
        │  vector [CLS] de 768
        ▼
Capa lineal 768 → 4 + softmax (nueva)
        │
        ▼
cs.CL / cs.CV / cs.IR / cs.LG

Entrenamiento: train (350) → mejor época y mejor configuración por macro-F1 en dev (75)
               → reentrenar con train+dev (425) → una sola evaluación en test (75)
```

### Normalización en la Tarea B: qué se hace y qué no

**Normalización de texto: no se hace a mano.** El texto entra crudo, sin la normalización N2 de la Etapa II (lemas, sin stopwords por POS), por las mismas razones de la Tarea A:
- SciBERT se preentrenó con texto científico natural; un texto lematizado y sin stopwords no se parece a lo que vio.
- Las stopwords y las flexiones aportan contexto a la atención (*not*, *without*, *for* cambian el sentido).
- Su tokenizador ya relaciona variantes (*detect*, *detection*, *detecting*) mediante subpalabras; lematizar no aporta.

**Lo que sí hace el tokenizador automáticamente** (no hay que programarlo, viene con el checkpoint *uncased*):

| Paso | Ejemplo |
|---|---|
| Pasa a minúsculas | *Sparse Attention* → *sparse attention* |
| Quita acentos | *naïve* → *naive* |
| Separa la puntuación | *model,* → *model* `,` |
| Divide en subpalabras (WordPiece, vocabulario `scivocab`) | *understanding* → *under* `##standing` |
| Agrega `[CLS]` al inicio y `[SEP]` al final | |
| Trunca a `max_length` y rellena con `[PAD]` los más cortos | 256 (FT-1) o 512 (FT-2) |

Es importante usar **el tokenizador del mismo checkpoint** (`AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")`): con otro, los IDs de los tokens no corresponderían a lo que el modelo aprendió.

**Normalización de vectores (L2): no se usa.** En la Tarea A la L2 servía para calcular el coseno entre consulta y documento. Aquí no se compara nada con nada: el vector `[CLS]` pasa directo a la capa de clasificación y el *softmax* lo convierte en probabilidades que suman 1.

**Normalización interna del modelo (LayerNorm): ya viene dentro.** Cada una de las 12 capas de SciBERT normaliza sus vectores internamente (*Layer Normalization*) para que el entrenamiento sea estable. Es parte de la arquitectura; no se configura ni se programa.

**Etiquetas:** no se normalizan, solo se convierten a números con un mapeo fijo (`label2id`: cs.CL → 0, cs.CV → 1, cs.IR → 2, cs.LG → 3), en el mismo orden que `CLASSES` de la Etapa II, para que las matrices de confusión salgan con los mismos ejes.

**Balance de clases:** no hace falta ponderarlas. Train tiene 87–88 documentos por clase y test 18–19, igual que en la Etapa II.

| Tipo de normalización | Etapa II (C02) | Tarea B (SciBERT) |
|---|---|---|
| De texto (lemas, stopwords) | Sí, N2 | **No** |
| Minúsculas | Sí, en N2 | Sí, la hace el tokenizador *uncased* |
| L2 de vectores | La hace `TfidfVectorizer` por defecto | **No** (no hay similitud) |
| Interna (LayerNorm) | No aplica | Sí, dentro del modelo |

### Cómo funciona, explicado paso a paso

#### Qué sabe SciBERT antes del fine-tuning

SciBERT se preentrenó con 1.14 millones de artículos científicos y una tarea simple: se tapaban palabras al azar y el modelo tenía que adivinarlas.

> "We propose a new [MASK] for image segmentation" → *method*

Para acertar millones de veces tuvo que aprender gramática, vocabulario científico y qué palabras van juntas. Pero **no sabe nada de cs.CL, cs.CV, cs.IR ni cs.LG**: eso es lo que le enseña el fine-tuning.

#### Qué le pasa a un documento por dentro

Ejemplo (inventado): *"Sparse attention for long video understanding…"*

1. **Tokenizador.** Pasa el texto a minúsculas y lo corta en subpalabras: `[CLS] sparse attention for long video under ##standing ... [SEP]`. `[CLS]` es un token especial al inicio. Si el texto pasa de `max_length` (256 o 512), se corta el final.
2. **Encoder de 12 capas.** Cada token empieza como un vector de 768 números. En cada capa, cada token "mira" a todos los demás (**atención**) y ajusta su vector según el contexto: *attention* junto a *video* termina distinto que *attention* junto a *language model*. Es la gran diferencia con el TF-IDF de C02, donde cada palabra cuenta sola, sin importar sus vecinas.
3. **Vector `[CLS]`.** Al final de las 12 capas, el vector de `[CLS]` resume todo el documento en 768 números.
4. **Capa de clasificación (nueva).** Convierte esos 768 números en 4 probabilidades, por ejemplo `cs.CL 0.05 · cs.CV 0.85 · cs.IR 0.03 · cs.LG 0.07` → predice cs.CV. Al principio sus pesos son aleatorios y predice al azar.

#### Qué es el fine-tuning

Es el entrenamiento con los 350 documentos de train, en bloques (*batches*) de 8:

1. El modelo predice la clase de los 8 documentos.
2. Se compara con la etiqueta real. Si el documento era cs.CV y le dio 0.85, el error es pequeño; si le dio 0.10, es grande. Ese error es la **loss** (entropía cruzada).
3. Se ajustan **todos** los pesos un poco para reducir el error: la capa nueva y también las 12 capas preentrenadas. El **learning rate** (2e-5 o 5e-5) decide el tamaño de cada ajuste.
4. Se repite con el siguiente bloque. Pasar por los 350 documentos es **una época**; se hacen 4.

Como el modelo ya entendía el lenguaje, 350 ejemplos bastan para enseñarle las 4 categorías. Desde cero harían falta muchísimos más datos.

#### Qué va después

1. Entrenar FT-1 y FT-2 con train, midiendo macro-F1 en dev al final de cada época.
2. Elegir la mejor configuración y su mejor época según dev (por ejemplo, "FT-2, época 3, macro-F1 0.82").
3. Reentrenar esa configuración con train+dev (425 documentos) durante ese número de épocas, como se hizo con C02.
4. Evaluar **una sola vez** en test: accuracy, macro-P/R/F1, F1 por clase y matriz de confusión.
5. Comparar con C02 en los mismos 75 documentos: métricas, F1 por clase (¿mejora cs.CL, 0.579?), matriz (¿baja cs.CL → cs.LG, 5 en C02?) y documento a documento.
6. Análisis de errores: mínimo 5 casos con ID, título, etiqueta real, predicción de cada modelo y explicación.

**Por qué test solo una vez:** si se mira test, se ajusta algo y se vuelve a medir, se está eligiendo con test y el resultado deja de ser una medición honesta. Todas las decisiones se toman con dev.

**En una línea:** SciBERT aporta la comprensión del lenguaje, el fine-tuning le enseña las 4 categorías, dev sirve para elegir, test para medir y C02 es la vara de comparación.

### Configuraciones (cambian learning rate y longitud)

| ID | lr | max_length | Batch efectivo | Épocas | Resto |
|---|---|---|---|---|---|
| FT-1 | 2e-5 | 256 | 8 | 4 | AdamW, weight decay 0.01, warmup 10 %, fp16 |
| FT-2 | 5e-5 | 512 | 8 (4 × 2 acumulación) | 4 | Igual que FT-1 |

**Qué son FT-1 y FT-2.** "FT" viene de *fine-tuning*. Son el **mismo modelo** (SciBERT con su capa de clasificación) entrenado de dos formas distintas, porque la especificación pide dos configuraciones:
- **FT-1, "conservadora y corta":** learning rate bajo (2e-5), así que cambia poco los pesos que SciBERT ya traía, y lee solo los primeros 256 tokens de cada documento.
- **FT-2, "agresiva y completa":** learning rate más alto (5e-5), así que adapta más el modelo, y lee hasta 512 tokens, es decir, el documento entero. Con 512 tokens no caben 8 documentos a la vez en la memoria de la T4, así que se procesan de 4 en 4 y se acumulan dos pasos antes de actualizar los pesos (4 × 2): el efecto es el mismo que un batch de 8.

Las dos se entrenan con train, se comparan por macro-F1 en dev, y la ganadora se reentrena con train+dev y se evalúa en test contra C02.

**Los términos de la columna "Resto":**
- **AdamW:** el algoritmo que ajusta los pesos en cada paso; es el estándar para Transformers.
- **Weight decay 0.01:** castiga los pesos muy grandes para reducir el sobreajuste.
- **Warmup 10 %:** durante el primer 10 % de los pasos, el learning rate sube poco a poco desde 0. Evita que los primeros ajustes, con la capa nueva todavía aleatoria, estropeen lo que SciBERT ya sabía.
- **fp16:** calcula con números de media precisión; entrena más rápido y usa menos memoria en la GPU, sin cambiar los resultados de forma apreciable.

**Por qué estas dos.** La especificación pide dos configuraciones con cambios de parámetros; se cambian los dos que más pesan en este problema:
- **`max_length` (256 contra 512).** Título + abstract tiene 205 palabras de media (máximo 343). Con el vocabulario de SciBERT son aproximadamente 1.3 tokens por palabra, unos 270 tokens: **con 256, más o menos la mitad de los documentos pierde el final del abstract**; con 512 casi ninguno. Verificar en Colab con el tokenizador y reportar el porcentaje truncado en cada configuración. La pregunta es si el final del abstract (resultados, aplicaciones) ayuda a distinguir la categoría.
- **Learning rate (2e-5 contra 5e-5).** Son los extremos del rango recomendado para BERT. Con pocos datos, un lr bajo cambia poco los pesos preentrenados; uno alto adapta más pero puede sobreajustar.

Cambian dos cosas a la vez, así que la comparación FT-1 contra FT-2 dice qué configuración es mejor, no cuál de los dos cambios es responsable. Se declara así en la presentación.

**Selección.** En cada época se evalúa en dev y se conserva el mejor checkpoint por macro-F1 (`load_best_model_at_end=True`). Se elige la configuración con mejor macro-F1 en dev; si la diferencia es menor que 1 punto (menos de un documento), se elige la de menor `max_length`, por más barata. Mismo umbral de empate que en la Etapa II. Con 350 ejemplos de train, la varianza entre semillas puede ser alta; si sobra tiempo, repetir la configuración elegida con 3 semillas y reportar media ± desviación en dev.

### Baseline (Etapa II): C02, LogisticRegression + TF-IDF (N2, unigramas)

| Split | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|
| dev | 0.800 | 0.801 | 0.802 | 0.799 |
| test | 0.760 | 0.768 | 0.762 | 0.761 |

F1 por clase en test: cs.CL 0.579, cs.CV 0.800, cs.IR 0.865, cs.LG 0.800. La confusión principal es cs.CL → cs.LG (5 de 19).

**Hipótesis:** el fine-tuning reduce la confusión entre cs.CL y cs.LG porque usa contexto y no solo palabras sueltas. Con 75 documentos en test, cada documento vale 1.33 puntos, así que las diferencias pequeñas no se deben sobreinterpretar. SciBERT se preentrenó con artículos anteriores a 2019 y puede tokenizar mal el vocabulario reciente sobre LLM.

### Protocolo igual al de C02

En la Etapa II, C02 se eligió con dev y **después se reentrenó con train+dev** antes de la evaluación en test (`src/etapa2/final.py`, `refit_on_train_dev`). Si el modelo ajustado solo se entrenara con train, llegaría a test con 75 documentos menos (350 contra 425) y la comparación le sería desfavorable.

Para que el protocolo sea el mismo:
1. FT-1 y FT-2 se entrenan con train y se evalúan en dev en cada época.
2. Se elige la configuración y su mejor época (`best_epoch`) por macro-F1 en dev.
3. Se reentrena esa configuración desde el checkpoint preentrenado con **train+dev**, durante `best_epoch` épocas, con la misma semilla. Ya no hay dev para elegir época; por eso se fija con el paso 2.
4. Se evalúa una sola vez en test.

| | C02 (Etapa II) | FT elegido (Etapa III) |
|---|---|---|
| Selección | Macro-F1 en dev | Macro-F1 en dev |
| Datos del modelo final | train+dev (425) | train+dev (425) |
| Test | Los mismos 75 documentos, una vez | Los mismos 75 documentos, una vez |
| Etiquetas | `primary_category`, 4 clases | Las mismas |

Antes de evaluar, comprobar que los 75 `document_id` de test coinciden con los de `results/etapa2/classification_predictions.tsv` (split `test`).

### Comparación directa con C02 en test

Los valores de C02 vienen de `results/etapa2/`; las columnas del FT se llenan al ejecutar. Diferencia = FT − C02, en puntos porcentuales absolutos.

#### Tabla 1: métricas globales en test

| Métrica | C02 | FT elegido | Diferencia (pp) |
|---|---|---|---|
| Accuracy | 0.760 | | |
| Macro-precision | 0.768 | | |
| Macro-recall | 0.762 | | |
| Macro-F1 | 0.761 | | |

#### Tabla 2: F1 por clase en test

| Clase | Soporte | C02 | FT elegido | Diferencia (pp) |
|---|---|---|---|---|
| cs.CL | 19 | 0.579 | | |
| cs.CV | 19 | 0.800 | | |
| cs.IR | 19 | 0.865 | | |
| cs.LG | 18 | 0.800 | | |

#### Tabla 3: matrices de confusión en test (filas = gold, columnas = predicho)

C02:

| gold \ pred | cs.CL | cs.CV | cs.IR | cs.LG |
|---|---|---|---|---|
| cs.CL | **11** | 2 | 1 | 5 |
| cs.CV | 3 | **14** | 1 | 1 |
| cs.IR | 3 | 0 | **16** | 0 |
| cs.LG | 2 | 0 | 0 | **16** |

FT elegido: misma tabla, al lado, con los mismos ejes. Se comenta qué celdas cambian, sobre todo cs.CL → cs.LG (5 en C02).

#### Tabla 4: acuerdo documento a documento

| | FT acierta | FT falla |
|---|---|---|
| **C02 acierta** | ambos aciertan | **FT empeora** |
| **C02 falla** | **FT mejora** | ambos fallan |

C02 falla 18 de los 75 documentos. Las dos celdas en negrita son las que explican la diferencia de accuracy. Se guarda en `results/etapa3/compare_test_per_doc.tsv` con `document_id, gold, pred_C02, pred_FT, categories, caso`.

**Prueba de McNemar** sobre esas dos celdas: dice si la diferencia entre los dos clasificadores es significativa con 75 documentos. Con cambios de pocos documentos, lo esperable es que no lo sea; se reporta igual.

#### Casos que se presentan (mínimo 5)

La especificación pide al menos cinco errores de clasificación. Se eligen de la Tabla 4:
- Al menos 2 donde **FT mejora** (C02 falla, FT acierta).
- Al menos 1 donde **FT empeora** (C02 acierta, FT falla).
- Al menos 2 donde **ambos fallan**.

Para cada uno: `document_id`, título, gold, predicción de C02, predicción del FT, categorías secundarias (cross-listing) y una explicación. Se separa lo observado (las predicciones, el cross-listing) de la hipótesis sobre la causa. Si alguna de las celdas queda vacía (por ejemplo, el FT no empeora en ningún documento), se dice explícitamente; no se inventan casos.

#### Hipótesis (se confirman o se descartan con los datos)

| Hipótesis | Cómo se comprueba |
|---|---|
| El FT reduce la confusión cs.CL → cs.LG, porque usa contexto y no solo palabras sueltas | Celda cs.CL → cs.LG en la Tabla 3 (5 en C02) |
| cs.CL sigue siendo la clase más difícil | F1 por clase en la Tabla 2 |
| Parte de los errores de ambos son artículos con cross-listing (p. ej. cs.CL listado también en cs.LG) | Columna `categories` de la Tabla 4 |
| El vocabulario reciente (LLM, agentes) perjudica a SciBERT | Revisar si los errores del FT se concentran en abstracts sobre LLM |

#### Costo

| | C02 | FT elegido |
|---|---|---|
| Hardware | CPU | GPU T4 |
| Entrenamiento | segundos | minutos (reportar `train_seconds`) |
| Parámetros | ~27k (6 689 términos × 4 clases) | 110M |

### Salidas

- `results/etapa3/ft_experiments.tsv`: `experiment_id, checkpoint, lr, max_length, batch, epochs, best_epoch, dev_accuracy, dev_macro_f1, train_seconds, selected`
- `results/etapa3/ft_predictions.tsv`: `document_id, gold_label, predicted_label, split, experiment_id`
- `results/etapa3/ft_metrics.tsv` y `ft_per_class.tsv`: mismo formato que en `results/etapa2/`
- `results/etapa3/confusion_matrices/ft_test.tsv` y `.png`
- `results/etapa3/compare_test_per_doc.tsv`: C02 y FT documento a documento en test (Tabla 4)
- `results/etapa3/ft_truncation.tsv`: tokens por documento y porcentaje truncado con 256 y 512

---

## 5. Análisis comparativo (foco de la presentación)

| Comparación | Baseline | Etapa III | Diferencia |
|---|---|---|---|
| Recuperación, nDCG@10 (y el resto de métricas) | abstract · unigram · binary | S01 | puntos porcentuales absolutos, en total y por dificultad |
| Recuperación por título | title · unigram · tfidf | S02 | igual que la fila anterior |
| Clasificación, macro-F1 en test (y el resto) | C02 LogisticRegression | FT elegido | puntos porcentuales absolutos, por clase incluida |

- Al menos 3 consultas con evidencia por consulta: una donde mejora, una donde queda igual y una donde empeora.
- Documentos de test que el baseline falla y el Transformer acierta, y al revés.
- Costo: tiempo de entrenamiento e inferencia y hardware, frente a segundos en CPU para la Etapa II.

### 5.1 Comparación directa: S01 contra la Fase I en abstract

Es la comparación principal de la Tarea A. Enfrenta el mejor baseline léxico (**abstract · unigram · binary**) con **S01** (BGE sobre abstract). Los valores de la Fase I vienen de `results/metrics_all_configs.tsv` y `results/per_query/abstract_unigram_binary.tsv`; las columnas de S01 se llenan al ejecutar.

#### Qué se mantiene y qué cambia

La comparación enfrenta dos paquetes: cambian el texto, la representación y la consulta. Los controles B01/S01-N2/S01-sin-prefix separan esos efectos; sin ellos, la diferencia se reporta como “método + preprocesamiento”, no como BGE puro.

| | Fase I (baseline) | Fase III (S01) | ¿Igual? |
|---|---|---|---|
| Campo | abstract | abstract | Sí |
| Documentos | 500 | 500 | Sí |
| Consultas | Q01–Q15 | Q01–Q15, mismo texto | Sí |
| Qrels | `qrels.tsv` | `qrels.tsv` (tag `benchmark-v2`) | Sí |
| Corte | Top-10 | Top-10 | Sí |
| Evaluación | Funciones de `src/evaluate.py` | Funciones de `src/evaluate.py` desde el adaptador | Sí |
| Similitud | Coseno con L2 | Coseno con L2 | Sí |
| Texto de entrada | Normalizado (lemas, sin stopwords por POS) | Crudo | **No**, es parte del método |
| Representación | Binaria dispersa, vocabulario del corpus | Densa, 384 dimensiones | **No**, es lo que se compara |
| Consulta | Normalizada, sin prefijo | Cruda, con prefijo de BGE | **No**, es parte del método |

#### Tabla 1: métricas medias por dificultad

Diferencia = S01 − Fase I, en puntos porcentuales absolutos (por ejemplo, 0.423 → 0.480 es **+5.7 pp**).

| Dificultad | Métrica | Fase I | S01 | Diferencia (pp) |
|---|---|---|---|---|
| Fácil | P@10 | 0.600 | | |
| | R@10 | 0.400 | | |
| | F1@10 | 0.480 | | |
| | MRR | 0.867 | | |
| | nDCG@10 | 0.526 | | |
| Media | P@10 | 0.500 | | |
| | R@10 | 0.346 | | |
| | F1@10 | 0.408 | | |
| | MRR | 1.000 | | |
| | nDCG@10 | 0.584 | | |
| Difícil | P@10 | 0.180 | | |
| | R@10 | 0.122 | | |
| | F1@10 | 0.145 | | |
| | MRR | 0.425 | | |
| | nDCG@10 | 0.159 | | |
| **Total** | P@10 | **0.427** | | |
| | R@10 | **0.289** | | |
| | F1@10 | **0.345** | | |
| | MRR | **0.764** | | |
| | nDCG@10 | **0.423** | | |

En la presentación se muestra una versión corta: nDCG@10 y MRR por dificultad, en una gráfica de barras agrupadas (Fase I contra S01). La tabla completa queda como material de respaldo.

#### Tabla 2: nDCG@10 por consulta

| Consulta | Dificultad | Texto | Relevantes | Fase I | S01 | Diferencia (pp) | Resultado |
|---|---|---|---|---|---|---|---|
| Q01 | Fácil | sequential recommendation with user behavior sequences | 15 | 0.674 | | | |
| Q02 | Fácil | long video understanding with vision-language models | 15 | 0.422 | | | |
| Q03 | Fácil | reranking retrieved documents with large language models | 15 | 0.346 | | | |
| Q04 | Fácil | video generation with diffusion models | 15 | 0.708 | | | |
| Q05 | Fácil | retrieval-augmented generation for multi-hop question answering | 15 | 0.481 | | | |
| Q06 | Media | on-policy self-distillation for reasoning models | 13 | 0.663 | | | |
| Q07 | Media | parameter-efficient fine-tuning with low-rank adapters | 15 | 0.532 | | | |
| Q08 | Media | policy optimization in reinforcement learning | 15 | 0.707 | | | |
| Q09 | Media | large language models as judges for evaluation | 15 | 0.344 | | | |
| Q10 | Media | multilingual language models for low-resource languages | 15 | 0.675 | | | |
| Q11 | Difícil | making neural networks smaller and faster | 15 | 0.080 | | | |
| Q12 | Difícil | AI reading hospital scans to detect illness | 11 | 0.000 | | | |
| Q13 | Difícil | defending AI systems against malicious manipulation | 14 | 0.222 | | | |
| Q14 | Difícil | peeking inside language models to explain their behavior | 15 | 0.139 | | | |
| Q15 | Difícil | assistants that remember past experiences | 15 | 0.353 | | | |

**Criterio para la columna "Resultado"**, fijado antes de ver los números para no acomodarlo:
- **Mejora:** diferencia ≥ +5 pp.
- **Igual:** diferencia entre −5 y +5 pp.
- **Empeora:** diferencia ≤ −5 pp.

Se reporta el conteo (por ejemplo, "mejora en 9, igual en 4, empeora en 2") en total y por dificultad. Gráfica: barras de la diferencia por consulta, ordenadas de Q01 a Q15 y coloreadas por dificultad.

#### Tabla 3: qué cambia dentro del Top-10

Para cada consulta, comparando los dos rankings documento a documento:

| Columna | Qué mide |
|---|---|
| `overlap` | Documentos que aparecen en los dos Top-10 (0 a 10) |
| `ganados` | Relevantes que S01 recupera y la Fase I no |
| `perdidos` | Relevantes que la Fase I recuperaba y S01 no |
| `unjudged_S01` | Documentos del Top-10 de S01 sin juicio en qrels (ver la limitación del sesgo léxico) |
| `rank_primer_relevante` | Posición del primer relevante en cada método (explica el MRR) |

Se guarda en `results/etapa3/compare_abstract_per_query.tsv`. Un `overlap` bajo con nDCG parecido significa que los métodos aciertan con documentos distintos, lo que justifica proponer una búsqueda híbrida.

#### Casos que se esperan (hipótesis, se confirman o se descartan con los datos)

| Consulta | Fase I | Qué se espera de S01 | Por qué |
|---|---|---|---|
| Q12 | 0.000 | Mejora | Ningún término útil sobrevive a la normalización (*hospital scans* no aparece; los abstracts dicen *MRI*, *X-ray*, *radiology*). Un embedding puede relacionar *hospital scans* con imagen médica |
| Q11 | 0.080 | Mejora | *smaller and faster* contra *quantization*, *pruning*, *compression*: es la paráfrasis típica |
| Q03 | 0.346 | Mejora | En la Fase I *reranking* se lematizó como `reranke`; BGE recibe la palabra completa |
| Q04, Q08 | ≈ 0.71 | Igual o empeora | Ya coinciden en palabras clave; un método semántico puede traer documentos del tema general (difusión en otros contextos, RL sin optimización de políticas) |

Si los resultados contradicen estas hipótesis, se reporta así; los casos que se presentan salen de la Tabla 2, no de esta lista.

#### Incertidumbre y significancia

Se aplica un **Wilcoxon pareado de dos colas** sobre los 15 nDCG@10 (Fase I contra S01; para S02, contra su baseline). Se reporta el valor p, pero no se usa como única prueba:

- **diferencia media** en puntos porcentuales;
- **IC bootstrap al 95 %** con 10 000 remuestreos pareados;
- **conteo** de consultas que mejoran, quedan igual o empeoran, con el umbral de ±5 pp definido antes de ver los resultados.

Con 15 consultas, una sola consulta puede mover el promedio varios puntos. Si el IC cruza 0, la mejora es consistente con los datos pero no concluyente con este benchmark. No se reporta “significativo” solo porque p < 0.05.

#### Qué se dice en la presentación

1. Una frase de veredicto con el número: "S01 sube nDCG@10 de 0.423 a X (+Y pp); la ganancia se concentra en las difíciles (0.159 → Z)".
2. La gráfica por dificultad.
3. Los 3 casos (mejora, igual, empeora) tomados de la Tabla 2, cada uno con los Top-10 de ambos métodos y la relevancia de cada documento.
4. La limitación de los qrels anotados por palabras clave, con el número de documentos sin juicio de la Tabla 3.

## 6. Análisis de errores

- **A:** consultas con peor nDCG@10, documentos relevantes que no entran al Top-10 y no relevantes que sí entran, con sus scores.
- **B:** documentos de test mal clasificados por el modelo ajustado, su `categories` (cross-listing) y si el baseline los acertaba.
- Separar lo observado (IDs y salidas reales) de las hipótesis sobre la causa.

---

## 7. Ejecución en Colab

El código corre en Colab (GPU T4) mediante `colab-mcp`, con Claude Code conectado a la sesión del navegador.

1. Clonar el repo en Colab (`git clone https://github.com/Angel788/PracticaMLNoticias.git`, rama `etapa3`); si el repo es privado, subir `data/` a Drive.
2. Instalar `sentence-transformers`, `transformers`, `datasets`, `accelerate` con versiones fijas y registrarlas en `requirements-etapa3.txt`.
3. Ejecutar la tarea A (minutos) y luego FT-1 y FT-2 (unos minutos cada una en T4).
4. Descargar `results/etapa3/` y confirmarlo en el repo. Los pesos ajustados no se suben a git.

### Estructura propuesta

```
src/etapa3/
  config.py          # rutas, semillas, nombres de modelos
  semantic.py        # tarea A: codificar, rankear, evaluar con src/evaluate.py
  finetune.py        # tarea B: entrenar FT-1/FT-2, seleccionar en dev, evaluar en test
  compare.py         # tablas y figuras Etapa I vs III y Etapa II vs III
notebooks/
  10_etapa3_completo.ipynb  # ejecución y resultados, paso a paso
results/etapa3/
```

---

## 8. Checklist

**Antes de empezar**
- [ ] Congelar `benchmark-v2` y registrar el hash de `qrels.tsv`
- [ ] Confirmar el baseline: 0.4230 (abstract · unigram · binary) y 0.3767 (title · unigram · tfidf); corregir o etiquetar `metrics_summary.tsv` (0.3913)
- [ ] Crear la rama `etapa3`
- [ ] Fijar versiones, revisión de BGE, dispositivo y semilla en `requirements-etapa3.txt` y `semantic_metadata.json`
- [ ] Verificar tokens: máximo, p95 y cuántos abstracts y `title + abstract` superan 512

**Tarea A**
- [ ] Implementar el adaptador de evaluación con `query_metrics`/`summarize` (no el CLI de `evaluate.py`)
- [ ] S01, S02 y, si hay tiempo, S03 ejecutadas y evaluadas
- [ ] Controles B01 (obligatorio), S01-N2 y S01-sin-prefix (opcionales)
- [ ] Rankings, métricas por dificultad y por consulta en `results/etapa3/`
- [ ] Wilcoxon + IC bootstrap + conteo mejora/igual/empeora
- [ ] `semantic_unjudged.tsv` con revisión manual de algunos documentos sin juicio
- [ ] `semantic_error_cases.tsv` con IDs, scores y observación (sin inventar causas)
- [ ] S04 (Specter2) solo si sobra tiempo; reportarlo como *domain adaptation*, no como baseline
- [ ] `semantic_timings.tsv` y `semantic_metadata.json`
- [ ] Comparación directa S01 vs. Fase I (Tablas 1–3 de la sección 5.1) y S02 vs. 0.3767
- [ ] Presentar los controles y decir qué parte de la diferencia viene de normalización y qué de representación

**Tarea B**
- [ ] Medir truncamiento con el tokenizador de SciBERT (256 y 512) → `ft_truncation.tsv`
- [ ] FT-1 y FT-2 entrenadas, selección por macro-F1 en dev registrada (con `best_epoch`)
- [ ] Reentrenar la elegida con train+dev durante `best_epoch` épocas (mismo protocolo que C02)
- [ ] Comprobar que los 75 documentos de test son los mismos que los de C02
- [ ] Evaluación única en test: accuracy, macro-P/R/F1, F1 por clase y matriz de confusión
- [ ] Comparación con C02: Tablas 1–4, McNemar y costo
- [ ] Mínimo 5 casos de clasificación (FT mejora, FT empeora, ambos fallan), sin inventar

**Cierre**
- [ ] Diapositiva de análisis de errores con evidencia de A y B
- [ ] `requirements-etapa3.txt` con versiones, semilla y revisión del modelo
- [ ] Presentación de 20 minutos según `mmp.pdf`
