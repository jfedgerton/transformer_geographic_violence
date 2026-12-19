"""Synthetic test of the MS_FIX block in scripts/phase4_scaling/transfer_eval_region_fullpreds.py (2026-12-19).
Builds a panel with build_panel.py's as-run months_since_last_event and all_count_roll1, runs the block exactly as
written in the eval script (text between its >>> and <<< markers), and checks it against months_since_fixed."""
import os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from test_months_since import months_since_as_run, months_since_fixed   # also re-runs that file's assertions

rng = np.random.default_rng(123)
rows = []
for g in range(40):
    n = int(rng.integers(5, 60))
    counts = rng.choice([0, 0, 0, 1, 3], size=n) if g % 3 else np.r_[[2], np.zeros(n - 2, int), [1]]   # long quiet runs
    for k, c in enumerate(counts):
        rows.append((g, f"{2000 + k // 12}-{k % 12 + 1:02d}", int(c)))
panel = pd.DataFrame(rows, columns=["grid_id", "year_month", "count_all_events"]).sample(frac=1, random_state=123)
panel = panel.sort_values(["grid_id", "year_month"]).reset_index(drop=True)
grp = panel.groupby("grid_id")
panel["all_count_roll1"] = grp["count_all_events"].apply(lambda x: x.shift(1).rolling(1, min_periods=1).sum()).reset_index(level=0, drop=True)
panel["months_since_last_event"] = grp["count_all_events"].apply(months_since_as_run).reset_index(level=0, drop=True).astype(float)
panel["violence_next_month"] = grp["count_all_events"].shift(-1).gt(0).astype(float).where(grp["count_all_events"].shift(-1).notna())
truth = grp["count_all_events"].apply(months_since_fixed).reset_index(level=0, drop=True).astype(float)

src = open(os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "phase4_scaling", "transfer_eval_region_fullpreds.py")).read()
block = re.search(r"# >>> MS_FIX.*?# <<< MS_FIX", src, re.S).group(0)
os.environ["MS_FIX"] = "1"
ns = {"os": os, "np": np, "pd": pd, "panel": panel, "OUT": "/x/eval_region_T.csv"}
exec(block, ns)
out = ns["panel"]["months_since_last_event"]
last = panel.groupby("grid_id").cumcount(ascending=False) == 0
assert (out[~last] == truth[~last]).all(), "MS_FIX block disagrees with months_since_fixed"
assert ns["OUT"] == "/x/eval_region_T_msfix.csv"

# MS_FIX=0 leaves the column untouched
p0 = panel.copy(); p0["months_since_last_event"] = grp["count_all_events"].apply(months_since_as_run).reset_index(level=0, drop=True).astype(float)
os.environ["MS_FIX"] = "0"; ns0 = {"os": os, "np": np, "pd": pd, "panel": p0.copy(), "OUT": "/x/a.csv"}
exec(block, ns0)
assert ns0["panel"]["months_since_last_event"].equals(p0["months_since_last_event"]) and ns0["OUT"] == "/x/a.csv"

# a gap in months must fail loudly
_c = panel.groupby("grid_id").cumcount(); _r = panel.index[(_c == 2) & ~last][0]   # an interior month
pg = panel.drop(index=_r).reset_index(drop=True); os.environ["MS_FIX"] = "1"
try:
    exec(block, {"os": os, "np": np, "pd": pd, "panel": pg, "OUT": "/x/a.csv"}); raise SystemExit("gap not caught")
except AssertionError as e:
    assert "not consecutive" in str(e), e; print("gap caught:", e)
print("all MS_FIX block assertions passed")
