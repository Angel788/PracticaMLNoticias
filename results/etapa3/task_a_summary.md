# Task A · resultados

## Comparación principal

| Método | nDCG@10 | Diferencia vs baseline |
|---|---:|---:|
| Etapa I · abstract · unigram · binary | 0.4230 | — |
| Etapa III · S01 BGE | 0.5767 | +15.37 pp |
| Etapa III · S02 BGE (título) | 0.4569 | +8.02 pp vs 0.3767 |
| Control B01 · VSM texto crudo | 0.2989 | -12.41 pp vs baseline |

## S01 por dificultad

| Dificultad | nDCG@10 |
|---|---:|
| Fácil | 0.6233 |
| Media | 0.7157 |
| Difícil | 0.3911 |

## Incertidumbre

- Wilcoxon pareado, 15 consultas: p = 0.0125
- Diferencia media: 15.37 pp
- IC bootstrap 95 %: [5.61, 25.46] pp
- Consultas: 10 mejoran, 3 igual, 2 empeoran (umbral ±5 pp)

## Lectura

- S01 mejora sobre todo en las consultas difíciles: 0.159 → 0.391.
- B01 (VSM con texto crudo) cae a 0.299: la normalización N2 sí importa para el VSM.
- S01 vs B01 separa representación densa de normalización; S01 vs baseline es el paquete completo.
- Unjudged en Top-10: S01 64/150 (42.7 %), S02 85/150 (56.7 %), B01 106/150 (70.7 %). Es una limitación de qrels, no un resultado.
- Truncamiento BGE: abstract 1/500; title+abstract 2/500.
