"""Test for months_since_last_event (scripts/build_panel.py step baseline; legacy copy in
scripts/phase4_scaling/05_build_baseline_features.py). Runs without data.
months_since_as_run is copied verbatim from build_panel.py (the code that produced the submitted results).
months_since_fixed is the corrected definition: event month -> 0; quiet month -> 1 + preceding consecutive
quiet months, capped at 12. A quiet month with no earlier event in the cell counts from the series start (cap 12)."""
import pandas as pd


def months_since_as_run(series):
    result = []
    for i in range(len(series)):
        if series.iloc[i] > 0:
            result.append(0)
        else:
            count = 0
            for j in range(i - 1, -1, -1):
                if series.iloc[j] > 0:
                    break
                count += 1
            result.append(min(count, 12))
    return pd.Series(result, index=series.index)


def months_since_fixed(series):
    result = []
    run = 0
    for v in series:
        if v > 0:
            run = 0
        else:
            run += 1
        result.append(min(run, 12))
    return pd.Series(result, index=series.index)


s = pd.Series([3, 0, 0, 5, 0])
old = months_since_as_run(s).tolist()
new = months_since_fixed(s).tolist()
print("input          ", s.tolist())
print("as run (bug)   ", old)
print("fixed          ", new)
assert old == [0, 0, 1, 0, 0], old          # documents the bug: quiet month after an event month = 0
assert new == [0, 1, 2, 0, 1], new          # spec from Jared
# cap at 12, and event months stay 0
long = pd.Series([1] + [0] * 15 + [2])
assert months_since_fixed(long).tolist() == [0] + list(range(1, 13)) + [12, 12, 12] + [0]
# quiet months always differ from event months after the fix (the bug's collision is gone)
assert (months_since_fixed(s)[s == 0] >= 1).all()
# on quiet months the fix is exactly the old value + 1 below the cap
q = (s == 0)
assert (months_since_fixed(s)[q] == (months_since_as_run(s)[q] + 1).clip(upper=12)).all()
print("all assertions passed")
