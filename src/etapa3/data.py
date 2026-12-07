"""Carga y validación de los datos de la Etapa III (sin modificarlos)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.etapa3 import config


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def load_corpus() -> pd.DataFrame:
    df = _read(config.RAW_CORPUS_PATH)
    required = {"arxiv_id", "title", "abstract", "primary_category", "categories"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en el corpus: {sorted(missing)}")
    if df["arxiv_id"].duplicated().any():
        raise ValueError("Hay arxiv_id duplicados")
    if df[["title", "abstract"]].eq("").any().any():
        raise ValueError("Hay título o abstract vacío")
    return df


def load_queries() -> pd.DataFrame:
    df = _read(config.QUERIES_PATH)
    if len(df) != 15:
        raise ValueError(f"Se esperaban 15 consultas, hay {len(df)}")
    return df


def load_qrels() -> dict[str, dict[str, int]]:
    df = _read(config.QRELS_PATH)
    qrels: dict[str, dict[str, int]] = {}
    for row in df.itertuples(index=False):
        qrels.setdefault(row.query_id, {})[row.document_id] = int(row.relevance)
    return qrels


def load_labeled() -> pd.DataFrame:
    df = _read(config.LABELED_PATH)
    if len(df) != 500:
        raise ValueError(f"Se esperaban 500 documentos etiquetados, hay {len(df)}")
    if set(df["split"]) != {"train", "dev", "test"}:
        raise ValueError("Splits inesperados")
    return df


def qrels_sha256() -> str:
    return hashlib.sha256(config.QRELS_PATH.read_bytes()).hexdigest()


def validate() -> dict:
    corpus = load_corpus()
    queries = load_queries()
    qrels = load_qrels()
    labeled = load_labeled()

    doc_ids = set(corpus["arxiv_id"])
    qrels_ids = {d for rels in qrels.values() for d in rels}
    if not qrels_ids <= doc_ids:
        raise ValueError("qrels tiene document_id que no están en el corpus")

    test_ids = set(labeled.loc[labeled["split"] == "test", "document_id"])
    if len(test_ids) != 75:
        raise ValueError(f"Test debe tener 75 documentos, tiene {len(test_ids)}")

    return {
        "corpus": len(corpus),
        "queries": len(queries),
        "qrels": sum(len(v) for v in qrels.values()),
        "labeled": len(labeled),
        "splits": labeled["split"].value_counts().to_dict(),
        "qrels_sha256": qrels_sha256(),
        "test_documents": len(test_ids),
    }
