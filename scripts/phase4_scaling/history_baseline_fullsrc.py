"""history_baseline_fullsrc.py -- transfer analysis 3 (2026-12-20): does the embedding beat the same 12-month event
history given to the forecaster as plain counts? CPU only. Env EVAL_REGION (required), MS_FIX=1 (required).

The encoder reads each cell's event sequence for months t-12..t-1 (at most 200 events). Here the same sequence is
flattened into counts over the fields the encoder reads (feature set e): events by event type, sub-event type,
actor-1 type, actor-2 type and month offset (1..12), plus the number of events. Actor names, which the encoder also
reads, are left out (hundreds of tokens); fatality bins, which it does not read, are left out too.
hist_base = XGBoost on the base features + these counts, trained on the held-out region's own 1990-01..2020-12
cell-months, exactly like the base model, and scored on its test cell-months (2022-01 on) in the order of
preds_region_M_..._s123_msfix.npz. The bootstrap compares it with base + embedding (comparison "history").
Outputs: outputs/preds_history_{region}_msfix.npz (grid_id, year_month, y, hist_base) and
         outputs/history_baseline_{region}_msfix.csv. Refuses to overwrite.
"""
import os, sys, json
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import average_precision_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regions import REGION_OF, REGIONS
from msfix import apply_msfix, NEED as MS_NEED

R = os.environ.get("XF_ROOT", "/storage/group/LiberalArts/default/jfe4_collab/tensor_geographic_violence/conflict_forecast")
RG = os.environ["EVAL_REGION"]; assert RG in REGIONS, RG
assert os.environ.get("MS_FIX", "0") == "1", "history baseline runs on the corrected feature only (MS_FIX=1)"
TRAIN_START, TRAIN_END, TEST_START = "1990-01", "2020-12", "2022-01"
HEAD_SEED = 123
BASE_COLS = ["violence_lag1", "violence_lag3", "violence_lag6", "spatial_lag_violence",
             "violent_count_roll1", "violent_count_roll3", "all_count_roll1", "any_event_lag1",
             "log_event_density_lag1", "months_since_last_event"]
SUPER_FIELDS = ["event_type", "sub_event_type", "actor1", "actor2", "actor1_type",
                "actor2_type", "month_offset", "fatalities", "deaths_civilians"]      # order of each event's tokens
COUNT_FIELDS = ["event_type", "sub_event_type", "actor1_type", "actor2_type", "month_offset"]   # encoder fields 0-6 minus actor names
MAX_SEQ_LEN = 200                                                                    # the encoder keeps the last 200
OUT_NPZ, OUT_CSV = f"{R}/outputs/preds_history_{RG}_msfix.npz", f"{R}/outputs/history_baseline_{RG}_msfix.csv"
assert not os.path.exists(OUT_NPZ) and not os.path.exists(OUT_CSV), f"refusing to overwrite {OUT_NPZ}"

vocabs = json.load(open(f"{R}/data_intermediate/vocab_super.json"))
SIZES = {f: max(vocabs[f].values()) + 1 for f in COUNT_FIELDS}
FI = {f: SUPER_FIELDS.index(f) for f in COUNT_FIELDS}


def history_counts(seqs):
    """Event-sequence JSON strings -> count matrix, one block of columns per field (token id 0 = padding, dropped)."""
    blocks = {f: np.zeros((len(seqs), SIZES[f]), np.float32) for f in COUNT_FIELDS}
    n = np.zeros(len(seqs), np.float32)
    for i, s in enumerate(seqs):
        ev = json.loads(s) if isinstance(s, str) else []
        ev = ev[-MAX_SEQ_LEN:]
        n[i] = len(ev)
        for e in ev:
            for f in COUNT_FIELDS:
                blocks[f][i, e[FI[f]]] += 1
    names = [f"h_{f}_{k}" for f in COUNT_FIELDS for k in range(1, SIZES[f])] + ["h_n_events"]
    M = np.concatenate([blocks[f][:, 1:] for f in COUNT_FIELDS] + [n[:, None]], axis=1)
    return M, names


# ---- corrected feature on the whole panel, then the held-out region's rows ----
fix = apply_msfix(pd.read_parquet(f"{R}/data_intermediate/baseline_features_super.parquet", columns=MS_NEED))
cols = ["grid_id", "year_month", "violence_next_month", "event_sequence"] + [c for c in BASE_COLS if c != "months_since_last_event"]
pan = pd.read_parquet(f"{R}/data_intermediate/baseline_features_super.parquet", columns=cols)
pan = pan.merge(fix[["grid_id", "year_month", "months_since_last_event"]], on=["grid_id", "year_month"], how="left", validate="one_to_one")
cm = pd.read_parquet(f"{R}/data_intermediate/baseline_features.parquet", columns=["grid_id", "year_month", "country"])
pan = pan.merge(cm, on=["grid_id", "year_month"], how="left", validate="one_to_one")
pan = pan[(pan["country"].map(REGION_OF) == RG) & pan["violence_next_month"].notna()].reset_index(drop=True)
assert pan["months_since_last_event"].notna().all()
pst = pd.read_parquet(f"{R}/data_intermediate/priogrid_static.parquet")
prio = [c for c in pst.columns if c != "grid_id"]
pan = pan.merge(pst, on="grid_id", how="left"); pan[prio] = pan[prio].fillna(0.0)
FEATS = BASE_COLS + prio
pan[FEATS] = pan[FEATS].fillna(0.0)
ym = pan["year_month"].astype(str).str[:7]
tr = ((ym >= TRAIN_START) & (ym <= TRAIN_END)).to_numpy(); te = (ym >= TEST_START).to_numpy()
assert tr.sum() > 0 and te.sum() > 0
keep = tr | te
H, hnames = history_counts(pan.loc[keep, "event_sequence"].tolist())
print(f"[{RG}] train={tr.sum():,} test={te.sum():,} history columns={len(hnames)}", flush=True)
X = np.concatenate([pan.loc[keep, FEATS].to_numpy(np.float32), H], axis=1)
y = pan.loc[keep, "violence_next_month"].to_numpy().astype(int)
trk, tek = tr[keep], te[keep]
clf = xgb.train({"objective": "binary:logistic", "max_depth": 6, "eta": 0.1, "subsample": 0.8,
                 "colsample_bytree": 0.8, "seed": HEAD_SEED}, xgb.DMatrix(X[trk], label=y[trk]), 200)
p = clf.predict(xgb.DMatrix(X[tek]))

# ---- align to the evaluator's test rows ----
ref = np.load(f"{R}/outputs/preds_region_M_contrastive_e_fullsrc_loro_{RG}_s123_msfix.npz", allow_pickle=True)
key = pd.Series(np.arange(int(tek.sum())), index=pd.MultiIndex.from_arrays(
    [pan.loc[keep].loc[tek, "grid_id"].astype(np.int64).to_numpy(), ym[keep][tek].to_numpy()]))
assert key.index.is_unique, "duplicate test cell-months"
pos = key.reindex(pd.MultiIndex.from_arrays([ref["grid_id"].astype(np.int64), np.asarray(ref["year_month"]).astype(str)])).to_numpy()
assert not np.isnan(pos).any() and len(pos) == len(key), "test rows differ from the evaluator's"
pos = pos.astype(int); yt = y[tek][pos]
assert np.array_equal(yt, ref["y"].astype(int)), "labels differ from the evaluator's"
hist = p[pos]; assert np.isfinite(hist).all()

np.savez_compressed(OUT_NPZ.replace(".npz", ".part.npz"), grid_id=ref["grid_id"], year_month=ref["year_month"], y=yt, hist_base=hist)
os.replace(OUT_NPZ.replace(".npz", ".part.npz"), OUT_NPZ)
res = pd.DataFrame([dict(region=RG, model=m, pr_auc=average_precision_score(yt, q), n=len(yt), n_pos=int(yt.sum()))
                    for m, q in [("hist_base", hist), ("base_local", ref["base"]), ("emb_base_local_s123", ref["emb_base"])]])
res.to_csv(OUT_CSV, index=False)
print(res.round(4).to_string(index=False), flush=True)
print(f"[done] {OUT_NPZ}", flush=True)
