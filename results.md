# Results

Task: forecast 10 s ahead from 60 s of history (OpenFAST, OC4 5 MW semi-submersible).

- Train: Hs 2, 4, 5 m (seeds 1 and 2)
- Validation: Hs 2, 4, 5 m (seed 3)
- Normal test: Hs 2, 4, 5 m (seed 4)
- Severe test: Hs 7 m (all 4 seeds, never used in training)

Settings were chosen on validation data only.

## Model comparison: RMSE (lower is better)

LSTM and TSMixer: mean ± standard deviation over 3 training seeds.

| Model | Tower, normal (kN·m) | Mooring, normal (N) | Tower, severe (kN·m) | Mooring, severe (N) |
|---|---|---|---|---|
| Persistence | 12274 | 20785 | 17176 | 44754 |
| Ridge | 2554 | 3956 | 11323 | 16682 |
| LSTM | 3416 ± 78 | 4753 ± 135 | 19883 ± 4952 | 30966 ± 3183 |
| TSMixer | 4423 ± 51 | 6233 ± 113 | 11816 ± 443 | 30930 ± 826 |

### Observations

- Ridge is best on all four measures.
- LSTM is better than TSMixer in normal seas. In severe seas, TSMixer is better on tower moment and the two are about equal on mooring tension.
- Tuning improved LSTM slightly in normal seas, but its severe-sea error rose.
- Validation data has no severe seas, so it cannot select for severe-sea performance.

## Physics-guided loss experiment (TSMixer, mean of 3 seeds)

All four versions use batches of 256 consecutive forecasts. Penalty weight = 1.

### RMSE

Severe-sea values are shown with standard deviation.

| Loss | Tower, normal | Mooring, normal | Tower, severe | Mooring, severe |
|---|---|---|---|---|
| MSE (control) | 4802 | 7043 | 12254 ± 784 | 31011 ± 1649 |
| + spectrum | 4885 | 7087 | 12001 ± 759 | 30417 ± 1116 |
| + wave-load | 5573 | 7935 | 13136 ± 1117 | 31772 ± 469 |
| + both | 5530 | 7917 | 13292 ± 1339 | 30695 ± 958 |

### Spectral error

| Loss | Tower, normal | Mooring, normal | Tower, severe | Mooring, severe |
|---|---|---|---|---|
| MSE (control) | 0.0341 | 0.0187 | 0.144 | 0.220 |
| + spectrum | 0.0269 | 0.0138 | 0.124 | 0.211 |
| + wave-load | 0.0409 | 0.0229 | 0.146 | 0.201 |
| + both | 0.0357 | 0.0201 | 0.164 | 0.199 |


### Observations

- The spectrum penalty reduces normal-sea spectral error without a meaningful RMSE change.
- Its severe-sea differences are within seed-to-seed variation.
- The wave-load penalty raises RMSE. Only one weight was tried.
- Consecutive-forecast batching is less accurate than shuffled batching.

## Limitations

- Severe runs have both higher waves and stronger wind.
- Wind is steady, not turbulent.
- Small tuning search. The chosen ridge alpha (0.01) is at the edge of its range.
- Test results from the first round had been seen before tuning.

## Hybrid model: ridge + LSTM correction

Ridge makes the forecast and a small LSTM (32 units) learns ridge's error.
RMSE, mean ± standard deviation over 3 training seeds.

| Model | Tower, normal (kN·m) | Mooring, normal (N) | Tower, severe (kN·m) | Mooring, severe (N) |
|---|---|---|---|---|
| Ridge | 2554 | 3956 | 11322 | 16681 |
| Hybrid | 2473 ± 7 | 3753 ± 6 | 11319 ± 47 | 16398 ± 12 |

- Normal seas: hybrid is 3.2% (tower) and 5.1% (mooring) better than ridge.
- Severe seas: tower is unchanged and mooring is 1.7% better.
- The ± values show training-seed variation only, not variation between sea realisations.

## Final test on new data

8 new runs (wave seeds 5 and 6 at Hs 2, 4, 5 and 7 m), created after the hybrid
model was fixed. RMSE; hybrid is the mean ± standard deviation over 3 training seeds.

| Model | Tower, normal (kN·m) | Mooring, normal (N) | Tower, severe (kN·m) | Mooring, severe (N) |
|---|---|---|---|---|
| Ridge | 2559 | 3972 | 11280 | 15952 |
| Hybrid | 2491 ± 6 | 3771 ± 5 | 11288 ± 61 | 15748 ± 29 |

- Normal seas: hybrid is 2.7% (tower) and 5.1% (mooring) better than ridge.
- Severe seas: tower is unchanged and mooring is 1.3% better.

## Transformer and N-HiTS

Compact implementations (patch Transformer, simplified N-HiTS), tuned on validation only.
RMSE, mean ± sample standard deviation over 3 training seeds.

| Model | Tower, normal (kN·m) | Mooring, normal (N) | Tower, severe (kN·m) | Mooring, severe (N) |
|---|---|---|---|---|
| Transformer | 3175 ± 38 | 4084 ± 76 | 9568 ± 213 | 16476 ± 465 |
| N-HiTS | 4139 ± 21 | 4995 ± 40 | 12606 ± 454 | 19589 ± 433 |

### Transformer on the 8 new runs

| Model | Tower, normal | Mooring, normal | Tower, severe | Mooring, severe |
|---|---|---|---|---|
| Ridge | 2559 | 3972 | 11281 | 15953 |
| Hybrid | 2491 | 3771 | 11288 | 15748 |
| Transformer | 3115 ± 32 | 4060 ± 80 | 9338 ± 207 | 15341 ± 396 |

Peak MAE on the new runs:

| Model | Tower, normal | Mooring, normal | Tower, severe | Mooring, severe |
|---|---|---|---|---|
| Ridge | 2059 | 3633 | 9082 | 20767 |
| Transformer | 2536 | 3402 | 9110 | 22033 |

- The Transformer lowers severe-sea tower RMSE by 17% against ridge.
- It is worse than ridge and the hybrid in normal seas.
- It does not improve severe-sea peak errors.
- N-HiTS does not beat ridge on any RMSE measure.

## Feature removal (RMSE)

Each input group is set to zero and the model retrained. Transformer: mean of 3 seeds.

| Model | Removed | Tower, normal | Mooring, normal | Tower, severe | Mooring, severe |
|---|---|---|---|---|---|
| Ridge | nothing | 2554 | 3956 | 11323 | 16682 |
| Ridge | waves | 2927 | 4274 | 9308 | 15760 |
| Ridge | wind | 2558 | 3961 | 11349 | 16521 |
| Ridge | motions | 3842 | 5015 | 13809 | 20401 |
| Ridge | past loads | 2642 | 4304 | 11347 | 17432 |
| Transformer | nothing | 3175 | 4084 | 9568 | 16476 |
| Transformer | waves | 3179 | 4144 | 9877 | 16893 |
| Transformer | wind | 3203 | 4044 | 9808 | 15882 |
| Transformer | motions | 3686 | 4599 | 10140 | 19260 |
| Transformer | past loads | 3691 | 4575 | 10588 | 15983 |

- Platform motions are the most important input group.
- Removing wave elevation helps ridge in severe seas and hurts it in normal seas.
- The Transformer's severe-sea tower advantage over ridge disappears when ridge has no wave input.
- Wind is steady in this dataset, so its removal result is not general.