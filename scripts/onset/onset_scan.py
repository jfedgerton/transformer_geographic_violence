# onset_scan.py (pipeline stage 11; ported 2026-12-22 from _claude_scratch/onset_scan_v2.py; v2 = ACLED-only coverage start
# + one onset per country per 24 months). Read only. CPU. Writes outputs/onset/onset_scan.csv and checks onset_list.csv.
# Rule (approved by Jared 2026-12-21). Country-month m (target month, label = violence in month t+1) is an onset if
#   (a) violent cells in m >= 20, (b) violent cells in m >= 3 x mean violent cells over m-24..m-1,
#   (c) ACLED (raw acled_full.csv, not UCDP) covers the country at least 24 months before m,
#   (d) at least 14 months of data from m on (war month 14 exists), (e) the previous month did not meet (a)-(b),
#   (f) no earlier kept onset in the same country within 24 months.
import os, sys, re, numpy as np, pandas as pd
R = "/storage/group/LiberalArts/default/jfe4_collab/tensor_geographic_violence/conflict_forecast"
if len(sys.argv) > 1 and sys.argv[1] == "--synthetic":
    v = np.array([0] * 40 + [50] * 30); ev = np.ones(70, bool); months = np.arange(70)
    df = pd.DataFrame(dict(country="X", tm=months, viol=v, anyev=ev))
    v2 = np.array([0] * 40 + [50] * 3 + [0] * 5 + [60] * 30)
    df = pd.concat([df, pd.DataFrame(dict(country="Y (Z)", tm=np.arange(78), viol=v2, anyev=True))])
    df = pd.concat([df, pd.DataFrame(dict(country="W", tm=months, viol=v, anyev=True))])
    COV = {"X": 0, "Y": 0, "W": 30}
else:
    sys.path.insert(0, f"{R}/scripts/phase4_scaling")
    from regions import REGION_OF
    a = pd.read_parquet(f"{R}/data_intermediate/baseline_features_super.parquet", columns=["grid_id", "year_month", "violence_next_month", "any_event_lag1"])
    b = pd.read_parquet(f"{R}/data_intermediate/baseline_features.parquet", columns=["grid_id", "year_month", "country"])
    d = a.merge(b, on=["grid_id", "year_month"], how="left"); del a, b
    assert d["country"].notna().mean() > 0.99, "country missing for many rows"
    d = d[d.violence_next_month.notna() & d.country.notna()]
    p = pd.PeriodIndex(d.year_month.astype(str), freq="M"); t = (p.year * 12 + p.month).to_numpy()
    d["tm"] = t + 1
    vt = d.groupby(["country", "tm"]).violence_next_month.sum().rename("viol")
    d["em"] = t - 1
    ev = d.groupby(["country", "em"]).any_event_lag1.max().rename("anyev"); ev.index.names = ["country", "tm"]
    df = pd.concat([vt, ev], axis=1).fillna({"viol": 0, "anyev": 0}).reset_index()
    ac = pd.read_csv(f"{R}/data_raw/acled_full.csv", usecols=["country", "event_date"])
    dt = pd.to_datetime(ac.event_date, errors="coerce"); assert dt.isna().mean() < 0.001, "unparsed ACLED dates"
    ac["m"] = dt.dt.year * 12 + dt.dt.month
    COV = ac.groupby("country").m.min().astype(int).to_dict()
rows, unmatched = [], []
for c, x in df.groupby("country"):
    x = x.sort_values("tm"); tm = x.tm.to_numpy(); v = x.viol.to_numpy().astype(float)
    assert (np.diff(tm) == 1).all(), f"month gap in {c}"
    key = re.sub(r"\s*\(.*\)$", "", c)
    if key not in COV: unmatched.append(c); continue
    cov0, last = COV[key], tm.max(); kept = []
    hit = np.zeros(len(tm), bool)
    for i in range(24, len(tm)):
        prior = v[i - 24:i].mean()
        hit[i] = (v[i] >= 20) and (v[i] >= 3 * prior)
    for i in np.where(hit)[0]:
        if i > 0 and hit[i - 1]: continue
        m = tm[i]
        if m - cov0 < 24 or last - m + 1 < 14: continue
        if kept and m - kept[-1] < 24: continue
        kept.append(m)
        y, mo = divmod(int(m) - 1, 12)
        rows.append(dict(country=c, onset=f"{y}-{mo + 1:02d}", violent_cells=int(v[i]), prior24_mean=round(float(v[i - 24:i].mean()), 1),
                         months_after=int(last - m + 1), test_months=int(last - m + 1 - 13),
                         region=("-" if c in ("X", "Y (Z)", "W") else REGION_OF.get(c, "UNMAPPED"))))
out = pd.DataFrame(rows).sort_values(["region", "onset"]) if rows else pd.DataFrame()
print(out.to_string(index=False)); print("[no ACLED match]", unmatched)
if len(sys.argv) > 1 and sys.argv[1] == "--synthetic":
    assert len(out) == 2 and list(out.country) == ["X", "Y (Z)"] and list(out.onset) == ["3-04", "3-04"] and unmatched == [], out
    print("synthetic ok")
else:
    OUT = f"{R}/outputs/onset/onset_scan.csv"; os.makedirs(os.path.dirname(OUT), exist_ok=True)
    assert not os.path.exists(OUT), f"refusing to overwrite {OUT}"
    out.to_csv(OUT, index=False); print(f"[done] {len(out)} onsets -> {OUT}")
    L = pd.read_csv(f"{R}/scripts/onset/onset_list.csv")   # every rule-selected reported onset must be found by the scan
    for r in L[L.selection == "rule"].itertuples():
        assert ((out.country == r.country) & (out.onset == r.onset) & (out.region == r.region)).any(), f"{r.country} {r.onset} not in the scan"
    print("[onset_list] rule-selected onsets all found by the scan")
