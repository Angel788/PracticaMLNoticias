# Task B · resultados

## Test (75 documentos, una sola evaluación)

| Métrica | C02 | SciBERT FT-1 | Diferencia |
|---|---:|---:|---:|
| Accuracy | 0.7600 | 0.8667 | +10.67 pp |
| Macro-precision | 0.7675 | 0.8688 | +10.13 pp |
| Macro-recall | 0.7617 | 0.8670 | +10.53 pp |
| Macro-F1 | 0.7610 | 0.8669 | +10.59 pp |

## F1 por clase

| Clase | C02 | FT-1 | Diferencia |
|---|---:|---:|---:|
| cs.CL | 0.5789 | 0.8421 | +26.32 pp |
| cs.CV | 0.8000 | 0.8889 | +8.89 pp |
| cs.IR | 0.8649 | 0.8718 | +0.69 pp |
| cs.LG | 0.8000 | 0.8649 | +6.49 pp |

## McNemar

- FT acierta y C02 falla: 10
- C02 acierta y FT falla: 2
- p = 0.0386

## Configuración

- FT-1: SciBERT, lr 2e-5, max_length 256, batch 8, 4 épocas; mejor época 3.
- Dev macro-F1: 0.8262.
- Refit con train+dev (425) durante 3 épocas; test una vez.
- FT-2 (5e-5, 512) no se completó por costo de CPU; queda pendiente para GPU/Colab.

## Lectura

- La mayor ganancia está en cs.CL: 0.579 → 0.842.
- La confusión cs.CL→cs.LG baja de 5 a 1; la matriz queda casi diagonal.
- 8 casos de error diversos en `ft_error_cases.tsv` (mínimo 5).
- El test se evaluó una sola vez; `test_evaluated.json` lo registra.
