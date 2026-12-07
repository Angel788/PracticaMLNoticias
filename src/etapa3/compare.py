"""Tablas y pruebas de la comparación Etapa I/II contra Etapa III."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.etapa3 import config, data, stats


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def _baseline_overall() -> pd.DataFrame:
    df = _read(config.ROOT / "results" / "metrics_all_configs.tsv")
    rows = []
    for field, ngram, repr_, label in [
        ("abstract", "unigram", "binary", "Etapa I · abstract · unigram · binary"),
        ("title", "unigram", "tfidf", "Etapa I · title · unigram · tfidf"),
    ]:
        sub = df[(df.field == field) & (df.ngram == ngram) & (df.repr == repr_) &
                 (df.difficulty_level == "all")]
        if sub.empty:
            continue
        rows.append({"method": label, **sub.iloc[0].drop(labels=["field", "ngram", "repr", "difficulty_level"]).to_dict()})
    return pd.DataFrame(rows)


def _task_a() -> tuple[pd.DataFrame, dict]:
    metrics = []
    for p in sorted(config.RESULTS_DIR.glob("semantic_metrics_*.tsv")):
        metrics.append(_read(p))
    if not metrics:
        raise FileNotFoundError("No hay semantic_metrics_*.tsv; corre Task A")
    sem = pd.concat(metrics, ignore_index=True)
    base = _baseline_overall()
    rows = []
    for _, r in sem[sem.difficulty_level == "all"].iterrows():
        rows.append({
            "experiment_id": r.experiment_id,
            "field": r.field,
            "P@10": r["P@10"], "R@10": r["R@10"], "F1@10": r["F1@10"],
            "MRR": r["MRR"], "nDCG@10": r["nDCG@10"],
        })
    comp = pd.DataFrame(rows)
    # Comparación directa S01 vs baseline de abstract; S02 vs title.
    details = []
    for exp, base_label in [("S01", "Etapa I · abstract · unigram · binary"),
                            ("S02", "Etapa I · title · unigram · tfidf")]:
        if exp not in set(comp.experiment_id):
            continue
        b = base[base.method == base_label]
        if b.empty:
            continue
        b = b.iloc[0]
        r = comp[comp.experiment_id == exp].iloc[0]
        details.append({
            "experiment_id": exp,
            "baseline": base_label,
            "base_nDCG@10": round(float(b["nDCG@10"]), 4),
            "stage3_nDCG@10": round(float(r["nDCG@10"]), 4),
            "diff_pp": round(100 * (float(r["nDCG@10"]) - float(b["nDCG@10"])), 2),
        })
    details = pd.DataFrame(details)
    comp.to_csv(config.RESULTS_DIR / "comparison_task_a.tsv", sep="\t", index=False)
    details.to_csv(config.RESULTS_DIR / "comparison_task_a_direct.tsv", sep="\t", index=False)

    # Wilcoxon + bootstrap S01 vs baseline por consulta.
    stats_out = {"primary": "S01 vs Etapa I abstract"}
    s01 = config.RESULTS_DIR / "semantic_per_query_S01.tsv"
    base_per = config.ROOT / "results" / "per_query" / "abstract_unigram_binary.tsv"
    if s01.exists() and base_per.exists():
        s = _read(s01).set_index("query_id")
        b = _read(base_per).set_index("query_id")
        common = sorted(set(s.index) & set(b.index))
        a = s.loc[common, "nDCG@10"].astype(float).to_numpy()
        c = b.loc[common, "nDCG@10"].astype(float).to_numpy()
        boot = stats.paired_bootstrap_ci(a, c, seed=config.SEED)
        stats_out.update({
            "n_queries": len(common),
            "wilcoxon_p": stats.wilcoxon_p(a, c),
            "mean_diff_pp": round(100 * boot["mean_diff"], 2),
            "ci95_pp": [round(100 * boot["ci_low"], 2), round(100 * boot["ci_high"], 2)],
            "improved": int(np.sum(a - c >= 0.05)),
            "tied": int(np.sum(np.abs(a - c) < 0.05)),
            "worse": int(np.sum(a - c <= -0.05)),
        })
    (config.RESULTS_DIR / "stats_task_a.json").write_text(
        json.dumps(stats_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return details, stats_out


def _task_b() -> tuple[pd.DataFrame, dict]:
    ft = _read(config.RESULTS_DIR / "ft_metrics.tsv")
    ft_pred = _read(config.RESULTS_DIR / "ft_predictions.tsv")
    c02 = _read(config.ROOT / "results" / "etapa2" / "classification_metrics.tsv")
    c02 = c02[(c02.split == "test") & (c02.experiment_id == "test")].iloc[0]
    c02_pred = _read(config.ROOT / "results" / "etapa2" / "classification_predictions.tsv")
    c02_pred = c02_pred[c02_pred.split == "test"]

    row = {
        "C02_macro_f1": round(float(c02.macro_f1), 4),
        "FT_macro_f1": round(float(ft.iloc[0].macro_f1), 4),
        "diff_pp": round(100 * (float(ft.iloc[0].macro_f1) - float(c02.macro_f1)), 2),
        "C02_accuracy": round(float(c02.accuracy), 4),
        "FT_accuracy": round(float(ft.iloc[0].accuracy), 4),
    }
    pd.DataFrame([row]).to_csv(config.RESULTS_DIR / "comparison_task_b.tsv", sep="\t", index=False)

    # McNemar sobre los mismos 75 documentos.
    merged = ft_pred.merge(
        c02_pred[["document_id", "predicted_label"]].rename(columns={"predicted_label": "c02_pred"}),
        on="document_id", how="inner")
    stats_out = {"n_test": len(merged), "macro_f1_diff_pp": row["diff_pp"]}
    if len(merged):
        stats_out.update(stats.mcnemar(
            merged.gold_label, merged.predicted_label, merged.c02_pred))
    (config.RESULTS_DIR / "stats_task_b.json").write_text(
        json.dumps(stats_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return pd.DataFrame([row]), stats_out


def main() -> int:
    print("Datos:", data.validate())
    try:
        a, sa = _task_a()
        print("\nTask A\n", a.to_string(index=False))
        print(json.dumps(sa, indent=2, ensure_ascii=False))
    except FileNotFoundError as e:
        print("Task A pendiente:", e)
    if (config.RESULTS_DIR / "ft_metrics.tsv").exists():
        b, sb = _task_b()
        print("\nTask B\n", b.to_string(index=False))
        print(json.dumps(sb, indent=2, ensure_ascii=False))
    else:
        print("Task B pendiente")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
