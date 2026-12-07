"""Pruebas e intervalos usados en la comparación de la Etapa III."""
from __future__ import annotations

import numpy as np
from scipy import stats


def wilcoxon_p(a, b) -> float:
    """Wilcoxon pareado de dos colas; devuelve nan si no hay diferencia."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("Las muestras deben ser pareadas")
    if np.allclose(a, b):
        return float("nan")
    return float(stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)


def paired_bootstrap_ci(a, b, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05):
    """IC percentil para la diferencia media (a - b), remuestreando pares."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("Las muestras deben ser pareadas")
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = np.mean(a[idx] - b[idx])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {
        "mean_diff": float(np.mean(a - b)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": n_boot,
        "seed": seed,
    }


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """McNemar exacto para dos clasificadores sobre los mismos documentos."""
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n01 = int(np.sum(a_ok & ~b_ok))  # A acierta, B falla
    n10 = int(np.sum(~a_ok & b_ok))  # B acierta, A falla
    if n01 + n10 == 0:
        p = 1.0
    else:
        p = float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
    return {
        "a_ok_b_fail": n01,
        "b_ok_a_fail": n10,
        "p_value": p,
    }
