"""Task B: fine-tuning de SciBERT para clasificar la categoría primaria."""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".cache" / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.etapa3 import config, data

import torch
if not torch.cuda.is_available():
    torch.set_num_threads(4)
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          EarlyStoppingCallback, Trainer, TrainingArguments,
                          set_seed)


def _versions() -> dict:
    names = ["torch", "transformers", "numpy", "pandas", "scikit-learn", "matplotlib"]
    out = {}
    for name in names:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def _tokenize(tokenizer, texts, labels, max_length: int):
    enc = tokenizer(
        list(texts),
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_attention_mask=True,
    )
    return TextDataset({k: v for k, v in enc.items()}, list(labels))


def _metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def token_stats(tokenizer, texts, max_lengths=(256, 512)) -> pd.DataFrame:
    rows = []
    lengths = [len(tokenizer(t, truncation=False)["input_ids"]) for t in texts]
    for ml in max_lengths:
        n_trunc = sum(1 for x in lengths if x > ml)
        rows.append({
            "max_length": ml,
            "n_documents": len(lengths),
            "p50_tokens": int(np.percentile(lengths, 50)),
            "p95_tokens": int(np.percentile(lengths, 95)),
            "max_tokens": int(max(lengths)),
            "n_truncated": n_trunc,
            "pct_truncated": round(100 * n_trunc / len(lengths), 2),
        })
    return pd.DataFrame(rows)


def _train_config(config_id: str, cfg: dict, train_df: pd.DataFrame, dev_df: pd.DataFrame,
                  tokenizer, out_dir: Path, seed: int):
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.SCIBERT_MODEL_ID,
        revision=config.SCIBERT_REVISION,
        num_labels=len(config.CLASSES),
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )
    train_ds = _tokenize(tokenizer, train_df["text"], train_df["label"].map(config.LABEL2ID), cfg["max_length"])
    dev_ds = _tokenize(tokenizer, dev_df["text"], dev_df["label"].map(config.LABEL2ID), cfg["max_length"])

    run_dir = out_dir / "checkpoints" / config_id
    steps_per_epoch = math.ceil(len(train_ds) / (cfg["batch"] * cfg["grad_accum"]))
    warmup_steps = max(1, int(0.1 * steps_per_epoch * cfg["epochs"]))
    args = TrainingArguments(
        output_dir=str(run_dir),
        learning_rate=cfg["lr"],
        per_device_train_batch_size=cfg["batch"],
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=cfg["grad_accum"],
        num_train_epochs=cfg["epochs"],
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        seed=seed,
        data_seed=seed,
        fp16=torch.cuda.is_available(),
        use_cpu=not torch.cuda.is_available(),
        max_grad_norm=1.0,
        lr_scheduler_type="linear",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        compute_metrics=_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )
    t0 = time.perf_counter()
    trainer.train()
    train_s = time.perf_counter() - t0

    evals = [x for x in trainer.state.log_history if "eval_macro_f1" in x]
    if not evals:
        raise RuntimeError(f"{config_id}: no hubo evaluación en dev")
    best = max(evals, key=lambda x: x["eval_macro_f1"])
    best_epoch = int(round(float(best["epoch"])))
    best_epoch = max(1, min(best_epoch, cfg["epochs"]))

    return {
        "experiment_id": config_id,
        "model": config.SCIBERT_MODEL_ID,
        "lr": cfg["lr"],
        "max_length": cfg["max_length"],
        "batch": cfg["batch"],
        "grad_accum": cfg["grad_accum"],
        "epochs": cfg["epochs"],
        "best_epoch": best_epoch,
        "dev_accuracy": round(float(best.get("eval_accuracy", float("nan"))), 4),
        "dev_macro_f1": round(float(best["eval_macro_f1"]), 4),
        "train_seconds": round(train_s, 1),
        "seed": seed,
    }


def _predict(trainer, ds, df, config_id):
    pred = trainer.predict(ds)
    logits = pred.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    preds = probs.argmax(axis=-1)
    return pd.DataFrame({
        "document_id": df["document_id"].to_numpy(),
        "gold_label": df["label"].to_numpy(),
        "predicted_label": [config.ID2LABEL[int(i)] for i in preds],
        "split": df["split"].to_numpy(),
        "experiment_id": config_id,
        "confidence": probs.max(axis=-1).round(4),
    })


def _refit_and_test(config_id: str, cfg: dict, best_epoch: int, train_df: pd.DataFrame,
                    dev_df: pd.DataFrame, test_df: pd.DataFrame, tokenizer,
                    out_dir: Path, seed: int):
    set_seed(seed)
    all_train = pd.concat([train_df, dev_df], ignore_index=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.SCIBERT_MODEL_ID,
        revision=config.SCIBERT_REVISION,
        num_labels=len(config.CLASSES),
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )
    train_ds = _tokenize(tokenizer, all_train["text"], all_train["label"].map(config.LABEL2ID), cfg["max_length"])
    test_ds = _tokenize(tokenizer, test_df["text"], test_df["label"].map(config.LABEL2ID), cfg["max_length"])

    run_dir = out_dir / "checkpoints" / f"{config_id}_refit"
    steps_per_epoch = math.ceil(len(train_ds) / (cfg["batch"] * cfg["grad_accum"]))
    warmup_steps = max(1, int(0.1 * steps_per_epoch * best_epoch))
    args = TrainingArguments(
        output_dir=str(run_dir),
        learning_rate=cfg["lr"],
        per_device_train_batch_size=cfg["batch"],
        gradient_accumulation_steps=cfg["grad_accum"],
        num_train_epochs=best_epoch,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        logging_steps=10,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        seed=seed,
        data_seed=seed,
        fp16=torch.cuda.is_available(),
        use_cpu=not torch.cuda.is_available(),
        max_grad_norm=1.0,
        lr_scheduler_type="linear",
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, compute_metrics=_metrics)
    t0 = time.perf_counter()
    trainer.train()
    train_s = time.perf_counter() - t0
    preds = _predict(trainer, test_ds, test_df, config_id)
    return preds, train_s


def evaluate_predictions(preds: pd.DataFrame) -> tuple[dict, pd.DataFrame, np.ndarray]:
    y = preds["gold_label"].to_numpy()
    p = preds["predicted_label"].to_numpy()
    metrics = {
        "accuracy": float(accuracy_score(y, p)),
        "macro_precision": float(precision_recall_fscore_support(y, p, average="macro", zero_division=0)[0]),
        "macro_recall": float(precision_recall_fscore_support(y, p, average="macro", zero_division=0)[1]),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
    }
    per = precision_recall_fscore_support(y, p, labels=config.CLASSES, zero_division=0)
    per_class = pd.DataFrame({
        "class": config.CLASSES,
        "precision": per[0],
        "recall": per[1],
        "f1": per[2],
        "support": per[3],
    })
    cm = confusion_matrix(y, p, labels=config.CLASSES)
    return metrics, per_class, cm


def _save_confusion(cm, path_tsv: Path, path_png: Path):
    pd.DataFrame(cm, index=config.CLASSES, columns=config.CLASSES).to_csv(path_tsv, sep="\t")
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(config.CLASSES)), config.CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(len(config.CLASSES)), config.CLASSES)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Gold")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path_png, dpi=160)
    plt.close(fig)


def run(config_ids: list[str], out_dir: Path, seed: int, force_test: bool, do_test: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "confusion_matrices").mkdir(exist_ok=True)

    labeled = data.load_labeled()
    train_df = labeled[labeled["split"] == "train"].reset_index(drop=True)
    dev_df = labeled[labeled["split"] == "dev"].reset_index(drop=True)
    test_df = labeled[labeled["split"] == "test"].reset_index(drop=True)
    if len(train_df) != 350 or len(dev_df) != 75 or len(test_df) != 75:
        raise ValueError("Splits inesperados")

    # Los 75 documentos de test deben ser exactamente los de C02.
    c02_path = config.ROOT / "results" / "etapa2" / "classification_predictions.tsv"
    if c02_path.exists():
        c02 = pd.read_csv(c02_path, sep="\t", dtype=str)
        c02_test = set(c02.loc[c02.split == "test", "document_id"])
        if c02_test != set(test_df["document_id"]):
            raise ValueError("Los document_id de test no coinciden con C02")

    tokenizer = AutoTokenizer.from_pretrained(
        config.SCIBERT_MODEL_ID, revision=config.SCIBERT_REVISION
    )
    trunc = token_stats(tokenizer, labeled["text"], (256, 512))
    trunc.to_csv(out_dir / "ft_truncation.tsv", sep="\t", index=False)
    print(trunc.to_string(index=False), flush=True)

    results = []
    for cid in config_ids:
        print(f"\n=== {cid} ===", flush=True)
        res = _train_config(cid, config.FT_CONFIGS[cid], train_df, dev_df, tokenizer, out_dir, seed)
        results.append(res)
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)

    exp = pd.DataFrame(results)
    # Desempate: si la diferencia es < 1 punto, se prefiere max_length menor.
    exp = exp.sort_values(["dev_macro_f1", "max_length"], ascending=[False, True]).reset_index(drop=True)
    best = exp.iloc[0]
    if len(exp) > 1 and abs(float(exp.iloc[0]["dev_macro_f1"]) - float(exp.iloc[1]["dev_macro_f1"])) < 0.01:
        best = exp.sort_values(["max_length", "dev_macro_f1"], ascending=[True, False]).iloc[0]
    exp["selected"] = exp["experiment_id"].eq(best["experiment_id"])
    exp.to_csv(out_dir / "ft_experiments.tsv", sep="\t", index=False)
    print("\nSeleccionada:", best["experiment_id"], "dev_macro_f1=", best["dev_macro_f1"], flush=True)

    if not do_test:
        print("\nModo dev-only: no se evaluó test.", flush=True)
        return exp, None

    guard = out_dir / "test_evaluated.json"
    if guard.exists() and not force_test:
        raise SystemExit(f"Test ya evaluado en {guard}; usa --force-test solo si es necesario.")

    cid = str(best["experiment_id"])
    cfg = config.FT_CONFIGS[cid]
    preds, refit_s = _refit_and_test(
        cid, cfg, int(best["best_epoch"]), train_df, dev_df, test_df, tokenizer, out_dir, seed
    )
    metrics, per_class, cm = evaluate_predictions(preds)

    preds.to_csv(out_dir / "ft_predictions.tsv", sep="\t", index=False)
    pd.DataFrame([{
        "experiment_id": cid,
        "split": "test",
        **{k: round(v, 4) for k, v in metrics.items()},
        "refit_seconds": round(refit_s, 1),
    }]).to_csv(out_dir / "ft_metrics.tsv", sep="\t", index=False)
    per_class.to_csv(out_dir / "ft_per_class.tsv", sep="\t", index=False)
    _save_confusion(cm, out_dir / "confusion_matrices" / "ft_test.tsv",
                    out_dir / "confusion_matrices" / "ft_test.png")

    meta = {
        "model": config.SCIBERT_MODEL_ID,
        "model_revision": config.SCIBERT_REVISION,
        "selected": cid,
        "best_epoch": int(best["best_epoch"]),
        "lr": cfg["lr"],
        "max_length": cfg["max_length"],
        "batch": cfg["batch"],
        "grad_accum": cfg["grad_accum"],
        "epochs": cfg["epochs"],
        "seed": seed,
        "train_documents": len(train_df) + len(dev_df),
        "test_documents": len(test_df),
        "test_metrics": {k: round(v, 4) for k, v in metrics.items()},
        "versions": _versions(),
        "test_evaluated": True,
    }
    (out_dir / "ft_training_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    guard.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nTest:", json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2), flush=True)
    print(per_class.to_string(index=False), flush=True)
    return exp, metrics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Task B: fine-tuning SciBERT (Etapa III)")
    parser.add_argument("--configs", default="FT-1,FT-2", help="FT-1,FT-2")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--force-test", action="store_true",
                        help="Rompe la guardia de test; usar solo para depurar")
    parser.add_argument("--no-test", action="store_true",
                        help="Solo entrena y selecciona en dev; no toca test")
    args = parser.parse_args(argv)
    ids = [x.strip() for x in args.configs.split(",") if x.strip()]
    unknown = [x for x in ids if x not in config.FT_CONFIGS]
    if unknown:
        raise SystemExit(f"Configuraciones desconocidas: {unknown}")
    run(ids, config.RESULTS_DIR, args.seed, args.force_test, do_test=not args.no_test)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
