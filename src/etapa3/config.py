"""Constantes de la Etapa III: rutas, modelos, semilla y versiones congeladas."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Entradas que no se modifican
RAW_CORPUS_PATH = ROOT / "data" / "scientific_raw_corpus.tsv"
QUERIES_PATH = ROOT / "data" / "benchmark" / "queries.tsv"
QRELS_PATH = ROOT / "data" / "benchmark" / "qrels.tsv"
LABELED_PATH = ROOT / "data" / "etapa2" / "labeled_documents.tsv"
NORMALIZED_PATH = ROOT / "data" / "etapa2" / "normalized_variants.tsv"

# Salidas
RESULTS_DIR = ROOT / "results" / "etapa3"
FIGURES_DIR = ROOT / "figures" / "etapa3"
MODELS_DIR = ROOT / "models" / "etapa3"

# La caché de Hugging Face debe vivir dentro del workspace (el HOME es de solo lectura).
HF_CACHE_DIR = ROOT / ".cache" / "huggingface"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE_DIR / "transformers"))
os.environ.setdefault("HF_DATASETS_CACHE", str(HF_CACHE_DIR / "datasets"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(HF_CACHE_DIR / "sentence_transformers"))

# Benchmark congelado
BENCHMARK_TAG = "benchmark-v2"
QRELS_SHA256 = "d89ecbb9531ca76ef8dd50c771eb6546727e8cdf8cd0f310d920c350852cf82a"
SEED = 0

# Modelos y revisiones (sha de Hugging Face)
BGE_MODEL_ID = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_MAX_LENGTH = 512
BGE_DIM = 384
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

SCIBERT_MODEL_ID = "allenai/scibert_scivocab_uncased"
SCIBERT_REVISION = "24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1"

CLASSES = ["cs.CL", "cs.CV", "cs.IR", "cs.LG"]
LABEL2ID = {label: i for i, label in enumerate(CLASSES)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

# Task A
FIELD_ABSTRACT = "abstract"
FIELD_TITLE = "title"
TOP_K = 10
SEMANTIC_CONFIGS = {
    "S01": {"model": "bge", "field": "abstract", "role": "principal"},
    "S02": {"model": "bge", "field": "title", "role": "título"},
    "S03": {"model": "bge", "field": "title_abstract", "role": "opcional"},
    "B01": {"model": "vsm_raw", "field": "abstract", "role": "control"},
}

# Task B
FT_CONFIGS = {
    "FT-1": {"lr": 2e-5, "max_length": 256, "batch": 8, "grad_accum": 1, "epochs": 4},
    "FT-2": {"lr": 5e-5, "max_length": 512, "batch": 4, "grad_accum": 2, "epochs": 4},
}
FT_DEVICE = "cpu"  # se sobreescribe a cuda si hay GPU
