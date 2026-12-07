"""Cierra Task B con la configuración elegida: refit train+dev y test una vez."""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.etapa3 import config, data, finetune
from transformers import AutoTokenizer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="FT-1")
    ap.add_argument("--best-epoch", type=int, required=True)
    ap.add_argument("--dev-macro-f1", type=float, required=True)
    ap.add_argument("--train-seconds", type=float, default=0.0)
    args = ap.parse_args(argv)

    out_dir = config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "confusion_matrices").mkdir(exist_ok=True)

    labeled = data.load_labeled()
    train_df = labeled[labeled.split == "train"].reset_index(drop=True)
    dev_df = labeled[labeled.split == "dev"].reset_index(drop=True)
    test_df = labeled[labeled.split == "test"].reset_index(drop=True)

    cfg = config.FT_CONFIGS[args.config]
    tokenizer = AutoTokenizer.from_pretrained(
        config.SCIBERT_MODEL_ID, revision=config.SCIBERT_REVISION
    )
    preds, refit_s = finetune._refit_and_test(
        args.config, cfg, args.best_epoch, train_df, dev_df, test_df,
        tokenizer, out_dir, config.SEED,
    )
    metrics, per_class, cm = finetune.evaluate_predictions(preds)

    preds.to_csv(out_dir / "ft_predictions.tsv", sep="\t", index=False)
    pd.DataFrame([{
        "experiment_id": args.config,
        "model": config.SCIBERT_MODEL_ID,
        "lr": cfg["lr"],
        "max_length": cfg["max_length"],
        "batch": cfg["batch"],
        "grad_accum": cfg["grad_accum"],
        "epochs": cfg["epochs"],
        "best_epoch": args.best_epoch,
        "dev_accuracy": None,
        "dev_macro_f1": args.dev_macro_f1,
        "train_seconds": args.train_seconds,
        "seed": config.SEED,
        "selected": True,
    }]).to_csv(out_dir / "ft_experiments.tsv", sep="\t", index=False)
    pd.DataFrame([{
        "experiment_id": args.config,
        "split": "test",
        **{k: round(v, 4) for k, v in metrics.items()},
        "refit_seconds": round(refit_s, 1),
    }]).to_csv(out_dir / "ft_metrics.tsv", sep="\t", index=False)
    per_class.to_csv(out_dir / "ft_per_class.tsv", sep="\t", index=False)
    finetune._save_confusion(cm, out_dir / "confusion_matrices" / "ft_test.tsv",
                             out_dir / "confusion_matrices" / "ft_test.png")

    meta = {
        "model": config.SCIBERT_MODEL_ID,
        "model_revision": config.SCIBERT_REVISION,
        "selected": args.config,
        "best_epoch": args.best_epoch,
        "lr": cfg["lr"],
        "max_length": cfg["max_length"],
        "batch": cfg["batch"],
        "grad_accum": cfg["grad_accum"],
        "epochs": cfg["epochs"],
        "seed": config.SEED,
        "train_documents": len(train_df) + len(dev_df),
        "test_documents": len(test_df),
        "test_metrics": {k: round(v, 4) for k, v in metrics.items()},
        "versions": finetune._versions(),
        "test_evaluated": True,
        "note": "FT-2 no se completó por costo de CPU; FT-1 fue la mejor en dev.",
    }
    (out_dir / "ft_training_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "test_evaluated.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Test:", json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2))
    print(per_class.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
