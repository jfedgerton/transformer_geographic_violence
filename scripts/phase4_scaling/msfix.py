"""msfix.py -- corrected months_since_last_event (2026-12-20), shared by the transfer analyses.

Same rule and checks as the MS_FIX block in transfer_eval_region_fullpreds.py: as run (build_panel.py), a quiet month
right after an event month got 0, the same value as an event month. Corrected value: 0 if the cell has any event in
month t, else min(as-run + 1, 12). Needs grid_id, year_month, count_all_events, all_count_roll1, months_since_last_event.
Test: pipeline/tests/test_msfix_block.py (the eval block) and pipeline/tests/test_transfer_analyses.py (this module).
"""
import numpy as np, pandas as pd

NEED = ["grid_id", "year_month", "count_all_events", "all_count_roll1", "months_since_last_event"]


def apply_msfix(panel):
    """Return a copy of panel (any row order) with months_since_last_event corrected. Fails loudly on any surprise."""
    miss = [c for c in NEED if c not in panel.columns]
    assert not miss, f"msfix: missing columns {miss}"
    p = panel.sort_values(["grid_id", "year_month"]).reset_index(drop=True)
    assert not p.duplicated(["grid_id", "year_month"]).any(), "msfix: duplicate cell-months"
    assert p["count_all_events"].notna().all() and p["months_since_last_event"].notna().all(), "msfix: missing values"
    per = pd.to_datetime(p["year_month"].astype(str)).dt.to_period("M")
    mi = (per.dt.year * 12 + per.dt.month).astype("int64")
    nmi = mi.groupby(p["grid_id"]).shift(-1)
    assert ((nmi.dropna() - mi[nmi.notna()]) == 1).all(), "msfix: months are not consecutive within a cell"
    first = p.groupby("grid_id").cumcount() == 0
    lag = p.groupby("grid_id")["count_all_events"].shift(1)
    assert (p.loc[~first, "all_count_roll1"] == lag[~first]).all(), "msfix: all_count_roll1 is not month t-1's count"
    ev = p["count_all_events"] > 0
    prev_ev = lag.fillna(0) > 0
    old = p["months_since_last_event"]
    assert (old[ev] == 0).all(), "msfix: event month not 0 as run"
    assert (old[~ev & prev_ev] == 0).all(), "msfix: expected collision missing"
    assert (old[~ev & ~prev_ev & ~first] >= 1).all(), "msfix: quiet run not >= 1 as run"
    assert (old[~ev & first] == 0).all(), "msfix: a quiet first month is not 0 as run"
    p["months_since_last_event"] = np.where(ev, 0, np.minimum(old + 1, 12)).astype(float)
    return p
