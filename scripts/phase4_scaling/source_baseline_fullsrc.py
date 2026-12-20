"""source_baseline_fullsrc.py -- transfer analysis 2 (2026-12-20): does training on the other regions' labels match
the pretrained embedding? CPU only. Env EVAL_REGION (required), MS_FIX=1 (required: corrected months_since).

For the held-out region, two XGBoost forecasters on the base features (same features, settings and seed as the base
model in transfer_eval_region_fullpreds.py):
  src_only   trained on the five source regions' cell-months, 1990-01..2020-12 (no held-out-region labels)
  src_local  trained on the source regions plus the held-out region's own 1990-01..2020-12 cell-months
Both score the held-out region's test cell-months (2022-01 on), the rows of preds_region_M_..._s123_msfix.npz, in
that file's order. The bootstrap compares them with the local base and base + embedding forecasts
(bootstrap_ci_fullsrc.py, comparisons src_only and src_local).
Outputs: outputs/preds_source_{region}_msfix.npz (grid_id, year_month, y, src_only, src_local) and
         outputs/source_baseline_{region}_msfix.csv (PR-AUC of each model). Refuses to overwrite.
"""
import os, sys
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import average_precision_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regions import REGION_OF, REGIONS
from msfix import apply_msfix, NEED as MS_NEED

R = os.environ.get("XF_ROOT", "/storage/group/LiberalArts/default/jfe4_collab/tensor_geographic_violence/conflict_forecast")
RG = os.environ["EVAL_REGION"]; assert RG in REGIONS, RG
assert os.environ.get("MS_FIX", "0") == "1", "source baseline runs on the corrected feature only (MS_FIX=1)"
TRAIN_START, TRAIN_END, TEST_START = "1990-01", "2020-12", "2022-01"     # same constants as the evaluator
HEAD_SEED = 123
BASE_COLS = ["violence_lag1", "violence_lag3", "violence_lag6", "spatial_lag_violence",
             "violent_count_roll1", "violent_count_roll3", "all_count_roll1", "any_event_lag1",
             "log_event_density_lag1", "months_since_last_event"]           # = base_cols in the evaluator
OUT_NPZ, OUT_CSV = f"{R}/outputs/preds_source_{RG}_msfix.npz", f"{R}/outputs/source_baseline_{RG}_msfix.csv"
assert not os.path.exists(OUT_NPZ) and not os.path.exists(OUT_CSV), f"refusing to overwrite {OUT_NPZ}"

# ---- panel, corrected feature, statics, region of each row ----
cols = sorted(set(["violence_next_month"] + BASE_COLS + MS_NEED))
pan = pd.read_parquet(f"{R}/data_intermediate/baseline_features_super.parquet", columns=cols)
pan = apply_msfix(pan)
cm = pd.read_parquet(f"{R}/data_intermediate/baseline_features.parquet", columns=["grid_id", "year_month", "country"])
pan = pan.merge(cm, on=["grid_id", "year_month"], how="left", validate="one_to_one")
pst = pd.read_parquet(f"{R}/data_intermediate/priogrid_static.parquet")
prio = [c for c in pst.columns if c != "grid_id"]
pan = pan.merge(pst, on="grid_id", how="left"); pan[prio] = pan[prio].fillna(0.0)
FEATS = BASE_COLS + prio                                                    # = BASE_FEATS in the evaluator
pan[FEATS] = pan[FEATS].fillna(0.0)
pan["region"] = pan["country"].map(REGION_OF)
pan = pan[pan["violence_next_month"].notna()].reset_index(drop=True)
ym = pan["year_month"].astype(str).str[:7]
in_train = (ym >= TRAIN_START) & (ym <= TRAIN_END)
src_tr = in_train & pan["region"].notna() & (pan["region"] != RG)
loc_tr = in_train & (pan["region"] == RG)
loc_te = (ym >= TEST_START) & (pan["region"] == RG)
assert src_tr.sum() > 0 and loc_tr.sum() > 0 and loc_te.sum() > 0
assert set(pan.loc[src_tr, "region"].unique()) == set(REGIONS) - {RG}, "source rows do not cover the five other regions"
print(f"[{RG}] source train={src_tr.sum():,} local train={loc_tr.sum():,} test={loc_te.sum():,}", flush=True)

X, y = pan[FEATS].to_numpy(np.float32), pan["violence_next_month"].to_numpy().astype(int)


def fit_predict(tr):
    clf = xgb.train({"objective": "binary:logistic", "max_depth": 6, "eta": 0.1, "subsample": 0.8,
                     "colsample_bytree": 0.8, "seed": HEAD_SEED}, xgb.DMatrix(X[tr], label=y[tr]), 200)
    return clf.predict(xgb.DMatrix(X[loc_te.to_numpy()]))


p_src = fit_predict(src_tr.to_numpy())
p_all = fit_predict((src_tr | loc_tr).to_numpy())

# ---- align to the evaluator's test rows (corrected run, seed 123) ----
ref = np.load(f"{R}/outputs/preds_region_M_contrastive_e_fullsrc_loro_{RG}_s123_msfix.npz", allow_pickle=True)
key = pd.Series(np.arange(int(loc_te.sum())), index=pd.MultiIndex.from_arrays(
    [pan.loc[loc_te, "grid_id"].astype(np.int64).to_numpy(), ym[loc_te].to_numpy()]))
assert key.index.is_unique, "duplicate test cell-months"
pos = key.reindex(pd.MultiIndex.from_arrays([ref["grid_id"].astype(np.int64), np.asarray(ref["year_month"]).astype(str)])).to_numpy()
assert not np.isnan(pos).any() and len(pos) == len(key), "test rows differ from the evaluator's"
pos = pos.astype(int); yt = y[loc_te.to_numpy()][pos]
assert np.array_equal(yt, ref["y"].astype(int)), "labels differ from the evaluator's"
src_only, src_local = p_src[pos], p_all[pos]
assert np.isfinite(src_only).all() and np.isfinite(src_local).all()

np.savez_compressed(OUT_NPZ.replace(".npz", ".part.npz"), grid_id=ref["grid_id"], year_month=ref["year_month"], y=yt,
                    src_only=src_only, src_local=src_local)
os.replace(OUT_NPZ.replace(".npz", ".part.npz"), OUT_NPZ)
res = pd.DataFrame([dict(region=RG, model=m, pr_auc=average_precision_score(yt, p), n=len(yt), n_pos=int(yt.sum()))
                    for m, p in [("src_only", src_only), ("src_local", src_local),
                                 ("base_local", ref["base"]), ("emb_base_local_s123", ref["emb_base"])]])
res.to_csv(OUT_CSV, index=False)
print(res.round(4).to_string(index=False), flush=True)
print(f"[done] {OUT_NPZ}", flush=True)
