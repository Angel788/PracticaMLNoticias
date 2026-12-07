"""Task A: recuperación semántica con BGE y control VSM sobre texto crudo."""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize as l2_normalize

from src.etapa3 import config, data
from src.evaluate import query_metrics, run_benchmark, summarize


def _versions() -> dict:
    names = ["numpy", "pandas", "scikit-learn", "scipy", "torch",
             "transformers", "sentence-transformers"]
    out = {}
    for name in names:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def _topk(scores: np.ndarray, doc_ids: list[str], k: int) -> list[int]:
    """Ordena por score descendente y desempata por document_id."""
    return sorted(range(len(doc_ids)), key=lambda i: (-float(scores[i]), doc_ids[i]))[:k]


def _rank_bge(docs: list[str], queries: list[str], field: str, limit_queries: int | None = None):
    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    model = SentenceTransformer(
        config.BGE_MODEL_ID,
        revision=config.BGE_REVISION,
        device="cpu",
        cache_folder=str(config.HF_CACHE_DIR),
    )
    model.max_seq_length = config.BGE_MAX_LENGTH
    corpus_emb = model.encode(
        docs,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    t_corpus = time.perf_counter() - t0

    t1 = time.perf_counter()
    q = queries if limit_queries is None else queries[:limit_queries]
    query_emb = model.encode(
        [config.BGE_QUERY_PREFIX + x for x in q],
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    t_queries = time.perf_counter() - t1

    t2 = time.perf_counter()
    scores = query_emb @ corpus_emb.T
    t_rank = time.perf_counter() - t2
    return scores, {"encode_corpus_s": t_corpus, "encode_queries_s": t_queries, "rank_s": t_rank, "model": config.BGE_MODEL_ID}


def _rank_vsm_raw(docs: list[str], queries: list[str]):
    """Control B01: VSM binario sobre texto crudo, sin N2."""
    t0 = time.perf_counter()
    vectorizer = CountVectorizer(
        binary=True,
        lowercase=False,
        preprocessor=None,
        tokenizer=str.split,
        token_pattern=None,
        dtype=np.float32,
    )
    X = l2_normalize(vectorizer.fit_transform(docs))
    t_corpus = time.perf_counter() - t0

    t1 = time.perf_counter()
    Q = l2_normalize(vectorizer.transform(queries))
    t_queries = time.perf_counter() - t1

    t2 = time.perf_counter()
    scores = (Q @ X.T).toarray()
    t_rank = time.perf_counter() - t2
    return scores, {"encode_corpus_s": t_corpus, "encode_queries_s": t_queries, "rank_s": t_rank, "model": "vsm_raw"}


def _rows_for_scores(scores, doc_ids, queries, qrels):
    rankings = []
    per_query = []
    for qi, q in enumerate(queries.itertuples(index=False)):
        order = _topk(scores[qi], doc_ids, config.TOP_K)
        ranked = [doc_ids[i] for i in order]
        for rank, i in enumerate(order, start=1):
            rankings.append({
                "query_id": q.query_id,
                "rank": rank,
                "document_id": doc_ids[i],
                "score": round(float(scores[qi, i]), 6),
            })
        m = query_metrics(ranked, qrels.get(q.query_id, {}), config.TOP_K)
        per_query.append({
            "query_id": q.query_id,
            "difficulty_level": q.difficulty_level,
            "query": q.query,
            "n_relevant": len(qrels.get(q.query_id, {})),
            **m,
        })
    return pd.DataFrame(rankings), pd.DataFrame(per_query)


def _write_outputs(config_id: str, model_label: str, field: str, rankings, per_query,
                   qrels, timings, docs_meta, out_dir: Path, extras: dict | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    rankings.to_csv(out_dir / f"semantic_rankings_{config_id}.tsv", sep="\t", index=False)

    per_query = per_query.copy()
    per_query.insert(0, "experiment_id", config_id)
    per_query.to_csv(out_dir / f"semantic_per_query_{config_id}.tsv", sep="\t", index=False)

    summary = summarize(per_query.drop(columns=["experiment_id"]))
    summary.insert(0, "experiment_id", config_id)
    summary.insert(1, "model", model_label)
    summary.insert(2, "field", field)
    summary.to_csv(out_dir / f"semantic_metrics_{config_id}.tsv", sep="\t", index=False)

    # Unjudged: todo el Top-10, con una columna para revisión manual.
    unj = []
    for row in rankings.itertuples(index=False):
        unj.append({
            "experiment_id": config_id,
            "query_id": row.query_id,
            "rank": row.rank,
            "document_id": row.document_id,
            "score": row.score,
            "unjudged": row.document_id not in qrels.get(row.query_id, {}),
            "reviewed_relevance": "",
            "note": "",
        })
    pd.DataFrame(unj).to_csv(out_dir / f"semantic_unjudged_{config_id}.tsv", sep="\t", index=False)

    # Casos de error: las 3 consultas con peor nDCG@10; se revisan a mano después.
    worst = per_query.sort_values("nDCG@10").head(3)
    cases = []
    for q in worst.itertuples(index=False):
        for row in rankings[rankings["query_id"] == q.query_id].itertuples(index=False):
            rel = qrels.get(q.query_id, {}).get(row.document_id, 0)
            cases.append({
                "experiment_id": config_id,
                "query_id": q.query_id,
                "document_id": row.document_id,
                "rank": row.rank,
                "score": row.score,
                "relevance": rel,
                "unjudged": row.document_id not in qrels.get(q.query_id, {}),
                "observation": "",
            })
    pd.DataFrame(cases).to_csv(out_dir / f"semantic_error_cases_{config_id}.tsv", sep="\t", index=False)

    pd.DataFrame([{**{"experiment_id": config_id, **timings}}]).to_csv(
        out_dir / f"semantic_timings_{config_id}.tsv", sep="\t", index=False)

    if extras:
        (out_dir / f"semantic_metadata_{config_id}.json").write_text(
            json.dumps(extras, indent=2, ensure_ascii=False), encoding="utf-8")


def run_config(config_id: str, out_dir: Path, limit_queries: int | None = None) -> dict:
    corpus = data.load_corpus()
    queries = data.load_queries()
    qrels = data.load_qrels()
    spec = config.SEMANTIC_CONFIGS[config_id]
    field = spec["field"]

    if field == "title":
        docs = corpus["title"].tolist()
    elif field == "title_abstract":
        docs = (corpus["title"] + ". " + corpus["abstract"]).tolist()
    else:
        docs = corpus["abstract"].tolist()

    if spec["model"] == "bge":
        scores, timings = _rank_bge(docs, queries["query"].tolist(), field, limit_queries)
        model_label = config.BGE_MODEL_ID
    else:
        scores, timings = _rank_vsm_raw(docs, queries["query"].tolist())
        model_label = "VSM binario (texto crudo)"

    q = queries if limit_queries is None else queries.iloc[:limit_queries].copy()
    rankings, per_query = _rows_for_scores(scores, corpus["arxiv_id"].tolist(), q, qrels)

    extras = {
        "experiment_id": config_id,
        "field": field,
        "model": model_label,
        "model_revision": config.BGE_REVISION if spec["model"] == "bge" else None,
        "query_prefix": config.BGE_QUERY_PREFIX if spec["model"] == "bge" else None,
        "dimension": config.BGE_DIM if spec["model"] == "bge" else None,
        "max_length": config.BGE_MAX_LENGTH if spec["model"] == "bge" else None,
        "top_k": config.TOP_K,
        "seed": config.SEED,
        "device": "cpu",
        "qrels_sha256": data.qrels_sha256(),
        "versions": _versions(),
        "platform": platform.platform(),
    }
    _write_outputs(config_id, model_label, field, rankings, per_query, qrels, timings,
                   {"n_docs": len(docs)}, out_dir, extras)
    return {"config": config_id, "n_docs": len(docs), "n_queries": len(q), **timings}


def adapter_smoke(out_dir: Path) -> dict:
    """Valida que el camino de métricas reproduce el baseline 0.4230."""
    queries = data.load_queries()
    qrels = data.load_qrels()
    rankings, metrics = run_benchmark(queries, qrels, "abstract", "unigram", "binary")
    summary = summarize(metrics)
    overall = summary[summary["difficulty_level"] == "all"].iloc[0].to_dict()
    result = {
        "expected_ndcg10": 0.4230,
        "observed_ndcg10": round(float(overall["nDCG@10"]), 4),
        "observed_mrr": round(float(overall["MRR"]), 4),
        "n_queries": len(queries),
        "rankings_rows": len(rankings),
        "ok": abs(float(overall["nDCG@10"]) - 0.4230) < 0.001,
    }
    (out_dir / "semantic_adapter_smoke.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Task A: recuperación semántica (Etapa III)")
    parser.add_argument("--configs", default="S01,S02,B01",
                        help="Lista separada por comas: S01,S02,S03,B01")
    parser.add_argument("--smoke", action="store_true",
                        help="Solo validar el adaptador con el baseline de la Etapa I")
    parser.add_argument("--limit-queries", type=int, default=None,
                        help="Para pruebas rápidas; no usar en la corrida final")
    args = parser.parse_args(argv)

    out_dir = config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        result = adapter_smoke(out_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["ok"] else 1

    ids = [x.strip() for x in args.configs.split(",") if x.strip()]
    unknown = [x for x in ids if x not in config.SEMANTIC_CONFIGS]
    if unknown:
        raise SystemExit(f"Configuraciones desconocidas: {unknown}")

    results = []
    for cid in ids:
        print(f"\n=== {cid} ===", flush=True)
        result = run_config(cid, out_dir, args.limit_queries)
        results.append(result)
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)

    print("\nListo. Resultados en", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
