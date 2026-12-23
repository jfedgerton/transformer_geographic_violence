"""transfer_rand_fullsrc.py (stage 10; ported 2026-12-22 from _claude_scratch/xfer_rand.py, which make_xfer_rand.py generated
from transfer_analyses_fullsrc.py, md5 5d775e09). Changes: outputs go to outputs/, no sys.path line. Parts 4 and 6 with
gain = PR-AUC(base + pretrained embedding) - PR-AUC(base + random-weight embedding), mean of seeds."""
"""transfer_analyses_fullsrc.py -- transfer analyses 4-7 (2026-12-20): what transfers? CPU only. Env SIZE (default M).

Reads the corrected-feature forecasts (preds_region_{SIZE}_..._msfix.npz, 3 seeds x 6 held-out regions), the saved
embeddings (emb_region_{SIZE}_...[_rand].npz, written by transfer_eval_region_fullpreds.py with EMB_ONLY=1), the test
cell-months' event sequences and each held-out encoder's seen-token list. Four parts, one output each:
  4 decomposition  gain of base + embedding over base (PR-AUC, mean of seeds) within subsets of test cell-months:
                   violence in month t-1, any events in the prior 12 months (none = zero embedding), activity tercile,
                   and the share of events whose actors the encoder never saw (unseen = <UNK>)
                   -> outputs/transfer_decomp_{SIZE}_msfix.csv
  6 distance       per region, share of test events with an unseen actor vs the region's gain
                   -> outputs/transfer_novelty_{SIZE}_msfix.csv
  5 probes         5-fold logistic-regression probes on the frozen embedding of the held-out region's test cell-months
                   with events (sample of 30,000), pretrained vs random-weight encoder: dominant event type
                   (balanced accuracy), state actor present, fatal event present, escalation in the last month,
                   violence next month (ROC-AUC); folds grouped by cell -> outputs/transfer_probes_{SIZE}.csv.
                   Event type and state actor can be read off the input tokens, so a random encoder can also score well;
                   escalation and violence next month are the informative probes.
  7 similarity     linear CKA between every pair of encoders (18 pretrained + 18 random) on one fixed sample of 20,000
                   cell-months -> outputs/transfer_cka_{SIZE}.csv (pairs) and transfer_cka_summary_{SIZE}.csv
Descriptive: no intervals here (the bootstrap covers the forecasting comparisons). Refuses to overwrite.
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regions import REGIONS

R = os.environ.get("XF_ROOT", "/storage/group/LiberalArts/default/jfe4_collab/tensor_geographic_violence/conflict_forecast")
O = f"{R}/outputs"
SIZE = os.environ.get("SIZE", "M"); assert SIZE in ("S", "M", "L"), SIZE
SEEDS = [123, 456, 789]
TEST_START = "2022-01"
MIN_POS = 20                   # a subset needs this many violent test cell-months to be scored
N_PROBE, PROBE_SEED = 30000, 123
SUPER_FIELDS = ["event_type", "sub_event_type", "actor1", "actor2", "actor1_type",
                "actor2_type", "month_offset", "fatalities", "deaths_civilians"]
F = {f: i for i, f in enumerate(SUPER_FIELDS)}
VOC = json.load(open(f"{R}/data_intermediate/vocab_super.json"))          # token ids looked up by name, never assumed
STATE = VOC["actor1_type"]["state"]; assert VOC["actor2_type"]["state"] == STATE
FATAL_MIN_BIN = VOC["fatalities"]["1-2"]; assert all(v >= FATAL_MIN_BIN for k, v in VOC["fatalities"].items() if k not in ("<PAD>", "0"))
MO1 = VOC["month_offset"]["1"]; MO_REST = [VOC["month_offset"][str(m)] for m in range(2, 13)]
ACTOR_SPECIAL = {VOC["actor1"]["<PAD>"], VOC["actor1"]["<UNK>"]}; assert ACTOR_SPECIAL == {VOC["actor2"]["<PAD>"], VOC["actor2"]["<UNK>"]}
OUTS = {k: f"{O}/{n}" for k, n in [("decomp", f"transfer_decomp_{SIZE}_rand_msfix.csv"), ("novelty", f"transfer_novelty_{SIZE}_rand_msfix.csv")]}
for v in OUTS.values(): assert not os.path.exists(v), f"refusing to overwrite {v}"
tag = lambda rg, sd: f"{SIZE}_contrastive_e_fullsrc_loro_{rg}_s{sd}"


def parse(seq, seen_a1, seen_a2):
    """One event-sequence string -> (n events, dominant event type, state actor, fatal, escalation, unseen-actor share)."""
    ev = json.loads(seq) if isinstance(seq, str) else []
    ev = ev[-200:]
    if not ev: return (0, -1, 0, 0, 0, np.nan)
    et = np.bincount([e[F["event_type"]] for e in ev])
    mo = np.bincount([e[F["month_offset"]] for e in ev], minlength=max(MO_REST + [MO1]) + 1)
    state = int(any(e[F["actor1_type"]] == STATE or e[F["actor2_type"]] == STATE for e in ev))
    fatal = int(any(e[F["fatalities"]] >= FATAL_MIN_BIN for e in ev))
    esc = int(mo[MO1] > mo[MO_REST].mean())
    unseen = np.mean([(e[F["actor1"]] not in ACTOR_SPECIAL and e[F["actor1"]] not in seen_a1) or
                      (e[F["actor2"]] not in ACTOR_SPECIAL and e[F["actor2"]] not in seen_a2) for e in ev])
    return (len(ev), int(np.argmax(et)), state, fatal, esc, float(unseen))


# ---- test-period event sequences, all regions ----
seqs = pd.read_parquet(f"{R}/data_intermediate/baseline_features_super.parquet", columns=["grid_id", "year_month", "event_sequence"])
seqs = seqs[seqs["year_month"].astype(str) >= TEST_START]
seqs = pd.Series(seqs["event_sequence"].to_numpy(), index=pd.MultiIndex.from_arrays(
    [seqs["grid_id"].astype(np.int64).to_numpy(), seqs["year_month"].astype(str).str[:7].to_numpy()]))
assert seqs.index.is_unique

decomp, novelty, probes, info = [], [], [], {}
for rg in REGIONS:
    st = json.load(open(f"{R}/data_intermediate/seen_tokens_fullsrc_loro_{rg}.json"))["tokens"]
    seen_a1, seen_a2 = set(st["actor1"]), set(st["actor2"])
    z = {sd: np.load(f"{O}/preds_region_{tag(rg, sd)}_msfix.npz", allow_pickle=True) for sd in SEEDS}
    zr = {sd: np.load(f"{O}/preds_region_{tag(rg, sd)}_rand_msfix.npz", allow_pickle=True) for sd in SEEDS}   # random-weight encoder
    gid, ym, y = z[123]["grid_id"].astype(np.int64), np.asarray(z[123]["year_month"]).astype(str), z[123]["y"].astype(int)
    for sd in SEEDS:
        assert np.array_equal(z[sd]["grid_id"].astype(np.int64), gid) and np.array_equal(z[sd]["y"].astype(int), y), f"{rg} s{sd}: rows differ"
        assert np.array_equal(zr[sd]["grid_id"].astype(np.int64), gid) and np.array_equal(zr[sd]["y"].astype(int), y), f"{rg} s{sd}: random rows differ"
    mi_ = pd.MultiIndex.from_arrays([gid, ym]); assert mi_.isin(seqs.index).all(), f"{rg}: test rows missing from the sequence file"
    s = seqs.reindex(mi_)
    assert len(s) == len(y)
    P = pd.DataFrame([parse(q, seen_a1, seen_a2) for q in s.to_numpy()], columns=["n", "dom_type", "state", "fatal", "esc", "unseen"])
    lag1 = z[123]["persistence"].astype(int)
    has = P["n"].to_numpy() > 0
    q1, q2 = np.quantile(P.loc[has, "n"], [1 / 3, 2 / 3])
    act = np.where(~has, "none", np.where(P["n"] <= q1, "low", np.where(P["n"] <= q2, "middle", "high")))
    un = P["unseen"].to_numpy()
    nov = np.where(~has, "none", np.where(un == 0, "all seen", np.where(un <= 0.5, "up to half unseen", "over half unseen")))
    factors = {"violence in month t-1": np.where(lag1 == 1, "yes", "no"), "events in prior 12 months": np.where(has, "yes", "no (zero embedding)"),
               "activity tercile": act, "unseen actors": nov, "all": np.full(len(y), "all")}
    for fac, lev in factors.items():
        for L in pd.unique(lev):
            m = lev == L; npos = int(y[m].sum())
            row = dict(region=rg, factor=fac, level=L, n=int(m.sum()), n_pos=npos, base_pr=np.nan, embbase_pr=np.nan, gain=np.nan)
            if npos >= MIN_POS and npos < m.sum():
                b = np.mean([average_precision_score(y[m], zr[sd]["emb_base"][m]) for sd in SEEDS])   # random-weight encoder
                e = np.mean([average_precision_score(y[m], z[sd]["emb_base"][m]) for sd in SEEDS])
                row.update(base_pr=b, embbase_pr=e, gain=e - b)
            decomp.append(row)
    ev_share = float(np.nansum(un * P["n"]) / P["n"].sum())
    gain_all = [r["gain"] for r in decomp if r["region"] == rg and r["factor"] == "all"][0]
    novelty.append(dict(region=rg, share_events_unseen_actor=ev_share, share_cellmonths_with_events=float(has.mean()), gain=gain_all))
    print(f"[{rg}] rows={len(y):,} with events={has.mean():.3f} unseen-actor event share={ev_share:.3f} gain={gain_all:+.4f}", flush=True)

# ---- decomposition and novelty outputs (equal-weight mean of regions added as ALL) ----
D = pd.DataFrame(decomp)
A = D.groupby(["factor", "level"])[["base_pr", "embbase_pr", "gain"]].mean().reset_index(); A["region"] = "ALL"
A[["n", "n_pos"]] = D.groupby(["factor", "level"])[["n", "n_pos"]].sum().to_numpy()
pd.concat([D, A[D.columns]]).rename(columns={"base_pr": "random_pr", "embbase_pr": "pretrained_pr"}).to_csv(OUTS["decomp"], index=False)
pd.DataFrame(novelty).to_csv(OUTS["novelty"], index=False)
pd.set_option("display.width", 160)
print("\n[4] gain by subset, mean of regions\n", A[["factor", "level", "n", "n_pos", "gain"]].round(4).to_string(index=False))
print("\n[6] novelty vs gain\n", pd.DataFrame(novelty).round(4).to_string(index=False))
print("[done] " + " ".join(OUTS.values()), flush=True)
