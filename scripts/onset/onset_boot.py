# onset_boot.py (pipeline stage 11; ported 2026-12-22 from _claude_scratch/onset_boot.py, run there with OB_MIN_YEAR=2021):
# intervals for onset fine-tuning, pretrained minus scratch PR-AUC (mean of 3 seeds).
# Shows two resampling units side by side: "cell" (PRIO-GRID cell) and "block5" (5x5-degree block, same ids as
# bootstrap_ci_fullsrc.py). Paired: one resample of units per replicate, same weights for both arms and all seeds.
# Test window = war months 14-37 (war month of the target month t+1). B=1000, seed 123. CPU. Refuses to overwrite.
import os, sys, glob, re, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
R = os.environ.get("OB_ROOT", "/storage/group/LiberalArts/default/jfe4_collab/tensor_geographic_violence/conflict_forecast")
B = int(os.environ.get("OB_B", "1000")); KS = [1, 3, 6, 12]; SEEDS = [123, 456, 789]; SIZE = os.environ.get("OB_SIZE", "M"); assert SIZE in ("S", "M", "L"), SIZE
OUT = f"{R}/outputs/onset/" + os.environ.get("OB_OUT", "onset_boot_post2020.csv" if SIZE == "M" else f"onset_boot_post2020_{SIZE}.csv"); os.makedirs(os.path.dirname(OUT), exist_ok=True)
assert not os.path.exists(OUT), f"refusing to overwrite {OUT}"
L = pd.read_csv(f"{R}/scripts/onset/onset_list.csv")   # reported onsets, in the order of the original run (sets seed [123, wi, k])
wars = [(r.label, r.key, int(r.onset[:4]), int(r.onset[5:7])) for r in L.itertuples()]
print("[onsets]", [w[0] for w in wars], flush=True)
def unit_ids(gid, unit):
    if unit == "cell": return gid
    row = (gid - 1) // 720; col = (gid - 1) % 720; return (row // 10) * 1000 + (col // 10)
rows = []
for wi, (label, key, wy, wmo) in enumerate(wars):
    fs = {(k, s): f"{R}/outputs/onset_ft/preds_{SIZE}_onset_{key}_k{k}_s{s}.npz" for k in KS for s in SEEDS}
    if not all(os.path.exists(f) for f in fs.values()): print(f"[skip] {label}: not all 12 runs finished", flush=True); continue
    for k in KS:
        z = {s: np.load(fs[(k, s)]) for s in SEEDS}
        if not all("ft_pretrained|1|0" in z[s].files and "ft_scratch|1|0" in z[s].files for s in SEEDS):   # below the positive floor: not estimable
            rows.append(dict(war=label, k=k, status="not estimable")); print(f"[not estimable] {label} k{k}", flush=True); continue
        gid = z[123]["__grid_id"].astype(np.int64); ym = z[123]["__year_month"].astype(str); y = z[123]["__y"].astype(int)
        for s in SEEDS: assert np.array_equal(z[s]["__grid_id"], gid) and np.array_equal(z[s]["__y"], y), f"{label} k{k} s{s}: rows differ"
        p = pd.PeriodIndex(ym, freq="M"); wm = (p.year * 12 + p.month + 1).to_numpy() - (wy * 12 + wmo) + 1
        m = (wm >= 14) & (wm <= 37); assert m.sum() > 0 and 0 < y[m].sum() < m.sum(), f"{label} k{k}: bad test window"
        P = {s: (z[s]["ft_pretrained|1|0"][m], z[s]["ft_scratch|1|0"][m]) for s in SEEDS}
        yy = y[m]
        est = np.mean([average_precision_score(yy, a) - average_precision_score(yy, b) for a, b in P.values()])
        r = dict(war=label, k=k, n_test=int(m.sum()), test_pos=int(yy.sum()), estimate=est,
                 seeds_pos=int(sum(average_precision_score(yy, a) > average_precision_score(yy, b) for a, b in P.values())))
        for unit in ("cell", "block5"):
            u, inv = np.unique(unit_ids(gid[m], unit), return_inverse=True)
            rng = np.random.default_rng([123, wi, k]); draws = []   # fixed per onset and k
            for _ in range(B):
                w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)
                if (w * yy).sum() == 0: continue
                draws.append(np.mean([average_precision_score(yy, a, sample_weight=w) - average_precision_score(yy, b, sample_weight=w) for a, b in P.values()]))
            r[f"{unit}_units"] = len(u); r[f"{unit}_lo"], r[f"{unit}_hi"] = np.quantile(draws, [0.025, 0.975])
        rows.append(r); print(r, flush=True)
D = pd.DataFrame(rows); D.to_csv(OUT, index=False); print(D.round(3).to_string(index=False))
