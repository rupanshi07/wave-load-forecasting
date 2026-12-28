# Baseline results

Task: forecast 10 s ahead from 60 s of history (OpenFAST, OC4 5 MW semi-submersible).

- Train: Hs 2, 4, 5 m (seeds 1 and 2)
- Validation: Hs 2, 4, 5 m (seed 3)
- Normal test: Hs 2, 4, 5 m (seed 4)
- Severe test: Hs 7 m (all 4 seeds, never used in training)

## RMSE (lower is better)
LSTM and TSMixer: mean ± standard deviation over 3 training seeds.

| Model | Tower, normal (kN·m) | Mooring, normal (N) | Tower, severe (kN·m) | Mooring, severe (N) |
|---|---|---|---|---|
| Persistence | 12274 | 20785 | 17176 | 44754 |
| Ridge | 3110 | 4389 | 11431 | 15901 |
| LSTM | 3534 ± 169 | 4887 ± 289 | 14111 ± 2701 | 25237 ± 3623 |
| TSMixer | 4776 ± 74 | 7105 ± 179 | 12504 ± 507 | 31474 ± 2445 |

## Observations

- Ridge is best on all four measures.
- LSTM beats TSMixer on three; TSMixer is better on severe tower moment.
- All models degrade badly in severe seas.

## Limitations

- Severe runs have both higher waves and stronger wind.
- Wind is steady, not turbulent.
- LSTM and TSMixer are not tuned. TSMixer seed 2 reached the 50-epoch limit.