# Results

Task: forecast 10 s ahead from 60 s of history (OpenFAST, OC4 5 MW semi-submersible).

- Train: Hs 2, 4, 5 m (seeds 1 and 2)
- Validation: Hs 2, 4, 5 m (seed 3)
- Normal test: Hs 2, 4, 5 m (seed 4)
- Severe test: Hs 7 m (all 4 seeds, never used in training)

Settings were chosen on validation data only.

## RMSE (lower is better)
LSTM and TSMixer: mean ± standard deviation over 3 training seeds.

| Model | Tower, normal (kN·m) | Mooring, normal (N) | Tower, severe (kN·m) | Mooring, severe (N) |
|---|---|---|---|---|
| Persistence | 12274 | 20785 | 17176 | 44754 |
| Ridge | 2554 | 3956 | 11323 | 16682 |
| LSTM | 3416 ± 78 | 4753 ± 135 | 19883 ± 4952 | 30966 ± 3183 |
| TSMixer | 4423 ± 51 | 6233 ± 113 | 11816 ± 443 | 30930 ± 826 |

## Observations

- Ridge is best on all four measures.
- LSTM is better than TSMixer in normal seas. In severe seas, TSMixer is better on tower moment and the two are about equal on mooring tension.
- Tuning improved LSTM slightly in normal seas, but its severe-sea error rose.
- Validation data has no severe seas, so it cannot select for severe-sea performance.

## Limitations

- Severe runs have both higher waves and stronger wind.
- Wind is steady, not turbulent.
- Small tuning search. The chosen ridge alpha (0.01) is at the edge of its range.
- Test results from the first round had been seen before tuning.