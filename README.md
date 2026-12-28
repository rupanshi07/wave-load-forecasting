# Wave-load forecasting on the OC4 semi-submersible

## Setup (Windows, from the project folder)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

## Smoke test (no OpenFAST needed)
    python src/fake_data.py
    python src/train.py
Then delete everything in data\ and lstm.pt.

## Real data
1. Get openfast_x64.exe from the OpenFAST GitHub releases, and the r-test repository
   at the SAME version tag.
2. Run the unmodified 5MW_OC4Semi_WSt_WavesWN case once. If it asks for DISCON.dll,
   add that controller DLL under 5MW_Baseline\ServoData.
3. python src/make_cases.py <r-test>\glue-codes\openfast <path>\openfast_x64.exe
4. Run run_all.bat, then: python src/collect.py <r-test>\glue-codes\openfast
   If channels are reported missing, add them to the OutList in the OpenFAST input
   files or correct the names in src/config.py.
5. python src/train.py

## Decisions to make before the next review
- Spectral penalty: a 10 s forecast only resolves 0.1 Hz steps, too coarse for wave and
  platform frequencies. Compute it over long stitched sequences (several hundred seconds).
- Wave-to-load penalty: write down its exact formula. One option is to match the
  wave-load cross-spectrum of predictions to that of the simulation.
- Call these "physics-guided" unless a governing equation is in the loss.
- Wind is steady here. Add TurbSim turbulent wind for the final dataset.

## Suggested split of work (4 people)
1. OpenFAST cases and data checks
2. LSTM, Transformer, persistence, ridge
3. N-HiTS, TSMixer, foundation model
4. Physics-guided losses, SHAP, related-work search

## Order
Data pilot -> baselines -> N-HiTS/TSMixer -> foundation model -> losses (ablation) -> SHAP
