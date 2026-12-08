"""Inferencia lista para una interfaz: clasificación SciBERT y búsqueda BGE.

Uso:
    from src.etapa3.inference import Classifier, Retriever
    clf = Classifier()
    clf.predict("A new method for video understanding")
    ret = Retriever()
    ret.search("making neural networks smaller and faster", k=5)

Los modelos viven en `models/etapa3/` y no necesitan GPU: funcionan en CPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.etapa3 import config


class Classifier:
    """SciBERT fine-tuned para las 4 clases primarias de arXiv."""

    def __init__(self, model_path: str | Path | None = None, device: str = "cpu"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.path = Path(model_path or (config.MODELS_DIR / "scibert_ft1"))
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.path)).to(device).eval()
        self.classes = list(config.CLASSES)
        self.max_length = 256

    def predict(self, texts: str | list[str], top_k: int = 4) -> list[dict]:
        import torch

        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        enc = self.tokenizer(
            batch, truncation=True, max_length=self.max_length,
            padding=True, return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        out = []
        for row in probs:
            order = np.argsort(-row)[:top_k]
            out.append({
                "label": self.classes[int(order[0])],
                "confidence": round(float(row[order[0]]), 4),
                "probabilities": {
                    self.classes[int(i)]: round(float(row[i]), 4) for i in range(len(self.classes))
                },
            })
        return out[0] if single else out


class Retriever:
    """BGE-small + embeddings precalculados del corpus (500 abstracts)."""

    def __init__(self, model_path: str | Path | None = None,
                 embeddings_path: str | Path | None = None,
                 doc_ids_path: str | Path | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(model_path or (config.MODELS_DIR / "bge-small-en-v1.5")),
                                         device="cpu")
        self.embeddings = np.load(embeddings_path or (config.MODELS_DIR / "corpus_embeddings.npy"))
        self.doc_ids = json.loads(Path(doc_ids_path or (config.MODELS_DIR / "corpus_doc_ids.json")).read_text())
        self.corpus = None
        self.prefix = config.BGE_QUERY_PREFIX

    def _ensure_corpus(self):
        if self.corpus is None:
            import pandas as pd
            self.corpus = pd.read_csv(config.RAW_CORPUS_PATH, sep="\t", dtype=str)
            self.corpus = self.corpus.set_index("arxiv_id")

    def search(self, query: str, k: int = 10) -> list[dict]:
        q = self.model.encode([self.prefix + query], normalize_embeddings=True,
                              convert_to_numpy=True)[0]
        scores = self.embeddings @ q
        order = np.argsort(-scores, kind="stable")[:k]
        self._ensure_corpus()
        out = []
        for rank, i in enumerate(order, start=1):
            did = self.doc_ids[int(i)]
            row = self.corpus.loc[did]
            out.append({
                "rank": rank,
                "document_id": did,
                "score": round(float(scores[int(i)]), 4),
                "title": row["title"],
                "primary_category": row["primary_category"],
            })
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Inferencia Etapa III")
    ap.add_argument("--text", default=None, help="Texto a clasificar")
    ap.add_argument("--query", default=None, help="Consulta de recuperación")
    args = ap.parse_args(argv)
    if args.text:
        print(json.dumps(Classifier().predict(args.text), indent=2, ensure_ascii=False))
    if args.query:
        print(json.dumps(Retriever().search(args.query), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
