"""Synthetic tests (no data) for the 2026-12-20 transfer-analysis code: msfix.apply_msfix, history_counts
(history_baseline_fullsrc.py), parse and cka (transfer_analyses_fullsrc.py). Functions are taken from the scripts'
source with ast, so the scripts' top-level code (which reads Roar data) never runs."""
import ast, os, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(HERE, "..", "..", "scripts", "phase4_scaling")
sys.path.insert(0, P); sys.path.insert(0, HERE)
from msfix import apply_msfix
from test_months_since import months_since_as_run, months_since_fixed


def funcs(fname, names, ns):
    tree = ast.parse(open(os.path.join(P, fname)).read())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), fname, "exec"), ns)
    return ns

# ---- msfix.apply_msfix: equals the corrected definition on a shuffled synthetic panel ----
rng = np.random.default_rng(123); rows = []
for g in range(30):
    n = int(rng.integers(5, 40)); c = rng.choice([0, 0, 0, 2], size=n)
    rows += [(g, f"{2000 + k // 12}-{k % 12 + 1:02d}", int(v)) for k, v in enumerate(c)]
p = pd.DataFrame(rows, columns=["grid_id", "year_month", "count_all_events"]).sort_values(["grid_id", "year_month"]).reset_index(drop=True)
grp = p.groupby("grid_id")
p["all_count_roll1"] = grp["count_all_events"].shift(1).fillna(0.0)          # real panel: 0 on a cell's first month
p["months_since_last_event"] = grp["count_all_events"].apply(months_since_as_run).reset_index(level=0, drop=True)
truth = grp["count_all_events"].apply(months_since_fixed).reset_index(level=0, drop=True).astype(float)
out = apply_msfix(p.sample(frac=1, random_state=1))
assert (out["months_since_last_event"].to_numpy() == truth.to_numpy()).all(), "apply_msfix disagrees with months_since_fixed"
bad = p.copy(); bad.loc[3, "all_count_roll1"] = 99
try: apply_msfix(bad); raise SystemExit("roll1 mismatch not caught")
except AssertionError as e: assert "all_count_roll1" in str(e)
print("msfix ok")

# ---- history_counts: counts per field, padding dropped, last 200 events kept ----
ns = dict(np=np, json=json, COUNT_FIELDS=["event_type", "month_offset"], SIZES={"event_type": 4, "month_offset": 13},
          FI={"event_type": 0, "month_offset": 6}, MAX_SEQ_LEN=200)
funcs("history_baseline_fullsrc.py", {"history_counts"}, ns)
ev = lambda et, mo: [et, 0, 0, 0, 0, 0, mo, 1, 1]
seqs = [json.dumps([ev(2, 1), ev(2, 3), ev(3, 1)]), "[]", None, json.dumps([ev(1, 12)] * 250)]
M, names = ns["history_counts"](seqs)
assert M.shape == (4, 3 + 12 + 1) and len(names) == M.shape[1]
assert M[0, names.index("h_event_type_2")] == 2 and M[0, names.index("h_event_type_3")] == 1
assert M[0, names.index("h_month_offset_1")] == 2 and M[0, names.index("h_n_events")] == 3
assert M[1].sum() == 0 and M[2].sum() == 0 and M[3, names.index("h_n_events")] == 200
print("history_counts ok")

# ---- parse: labels and unseen-actor share ----
ns = funcs("transfer_analyses_fullsrc.py", {"parse"}, dict(np=np, json=json,
           F={f: i for i, f in enumerate(["event_type", "sub_event_type", "actor1", "actor2", "actor1_type",
                                           "actor2_type", "month_offset", "fatalities", "deaths_civilians"])}, STATE=3, FATAL_MIN_BIN=2,
           MO1=1, MO_REST=list(range(2, 13)), ACTOR_SPECIAL={0, 1}))
e = lambda et, a1, a2, t1, mo, fat: [et, 0, a1, a2, t1, 2, mo, fat, 1]
s = json.dumps([e(5, 10, 11, 3, 1, 1), e(5, 12, 0, 4, 1, 3), e(2, 10, 0, 4, 5, 1)])
n, dom, state, fatal, esc, unseen = ns["parse"](s, {10}, {11})
assert (n, dom, state, fatal, esc) == (3, 5, 1, 1, 1) and abs(unseen - 1 / 3) < 1e-12, (n, dom, state, fatal, esc, unseen)
assert ns["parse"]("[]", set(), set())[0] == 0 and ns["parse"](None, set(), set())[0] == 0
print("parse ok")

# ---- cka: 1 for a rotation of the same space, near 0 for independent noise ----
ns = funcs("transfer_analyses_fullsrc.py", {"cka"}, dict(np=np))
X = rng.normal(size=(2000, 16)); Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
assert abs(ns["cka"](X, X @ Q) - 1) < 1e-9 and ns["cka"](X, rng.normal(size=(2000, 16))) < 0.05
print("cka ok")
print("all transfer-analysis assertions passed")
