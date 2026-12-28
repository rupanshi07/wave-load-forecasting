\# Baseline results



Task: forecast 10 s ahead from 60 s of history (OpenFAST, OC4 5 MW semi-submersible).



\- Train: Hs 2, 4, 5 m (seeds 1 and 2)

\- Validation: Hs 2, 4, 5 m (seed 3)

\- Normal test: Hs 2, 4, 5 m (seed 4)

\- Severe test: Hs 7 m (all 4 seeds, never used in training)



\## RMSE (lower is better)



| Model | Tower, normal (kN·m) | Mooring, normal (N) | Tower, severe (kN·m) | Mooring, severe (N) |

|---|---|---|---|---|

| Persistence | 12274 | 20785 | 17176 | 44754 |

| Ridge | 3110 | 4389 | 11431 | 15901 |

| LSTM | 3404 | 4711 | 11122 | 21217 |



\## Observations



\- Ridge and LSTM are far better than persistence in normal seas.

\- Ridge beats the LSTM on three of the four measures.

\- Both degrade badly in severe seas.



\## Limitations



\- Severe runs have both higher waves and stronger wind, so their effects are not separated.

\- Wind is steady, not turbulent.

\- One LSTM setup and one training seed.

