INPUTS = ["Wave1Elev", "Wind1VelX", "PtfmSurge", "PtfmHeave", "PtfmPitch"]
TARGETS = ["TwrBsMyt", "FAIRTEN1"]   # tower-base fore-aft moment, fairlead tension line 1
DT = 0.2            # s, output step
LOOKBACK = 300      # 60 s of history
HORIZON = 50        # 10 s ahead
STRIDE = 5          # 1 s between training windows
TRANSIENT = 600.0   # s dropped from the start of each run
SEVERE_HS = 6.0     # m; runs at or above this are used only for testing
