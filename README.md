# Spatial Violence Embeddings for Geographic Transfer Learning

Code for "Spatial Violence Embeddings for Geographic Transfer Learning" (Jared F. Edgerton).
A transformer encoder is pretrained without labels on political violence event records from five world regions and
transferred to the sixth (leave-one-region-out, LORO). Units are PRIO-GRID 0.5-degree cell-months. The target is any
violent event (battles, explosions/remote violence, violence against civilians) in the cell in month t+1. Models train
on months through December 2020, and all reported conflict forecasts are for January 2022 onward. The main metric is
PR-AUC.

## Reproducing the results
`pipeline/README.md` describes the driver. `bash pipeline/run.sh all` runs every stage (00 checks, 01 panel,
02 pretraining, 03 frozen evaluation, 04 fine-tuning grids, 05 bootstraps, 06 alerts, 07 appendix, 08 Brazil,
09 figures and tables, 10 corrected feature and transfer analyses) on a Slurm cluster. `pipeline/manifest.csv` lists every file the pipeline runs, with md5 hashes.
The scripts in `scripts/` that the pipeline runs are the code that produced the reported results; the 2026-12 switches
`MS_FIX` and `EMB_ONLY` (stage 10) are off by default and leave stages 00-09 unchanged.
Files in `scripts/` that the manifest does not list are earlier exploratory code kept for provenance; they produce no
reported result. `legacy/` holds superseded figure and table scripts.

Seeds: encoders 123, 456, 789. Every XGBoost head uses seed 123, and training-share draws and bootstraps use fixed
seeds set inside the scripts.

## Data and licensing
No raw or derived event data, panels, vocabularies, model checkpoints or forecasts are in this repository.
- ACLED: obtain under your own ACLED licence (https://acleddata.com). The reported results use an ACLED export
  accessed May 9, 2026. ACLED's terms do not allow redistribution of the data or of models trained on it, so the
  ACLED-trained encoders are not released.
- UCDP GED 25.1 (CC BY 4.0) and PRIO-GRID 2.0: public; see `DATA.md`.
- The pipeline merges ACLED and UCDP events without cross-source deduplication (documented in the paper).

The public encoder on Hugging Face (`jfedgerton/geoconflict-encoder-mini`, CC BY-NC 4.0) is a separate, smaller model
trained only on UCDP GED. It is built by `scripts/ucdp_release/`, whose scripts refuse any input path containing ACLED
data. No ACLED-trained checkpoint has been published. The public model is not the encoder evaluated in the paper.

## Known issue and its correction
- `months_since_last_event` in the base features (`scripts/build_panel.py`, step baseline) is off by one in quiet
  months: a quiet month right after an event month gets 0, the same value as an event month. It is the base model's
  only month-t feature and enters both the base model and the base-plus-embedding model. The embeddings are not
  affected (event sequences cover months t-12 to t-1). `pipeline/tests/test_months_since.py` documents the bug.
- Stage 10 reruns the frozen evaluation, random-weight control, bootstraps and alert chain with the corrected feature
  (`MS_FIX=1`, applied in the evaluator and in `scripts/phase4_scaling/msfix.py`); every output carries `_msfix`, so
  the as-run outputs stay as they were. Corrected medium-encoder nested gain, all regions: +0.0095 [+0.0068, +0.0125]
  (as run +0.0126). The fine-tuning share grids (stage 04) still use the as-run feature. Stage 10 is written for a
  fresh tree; on the current tree its jobs were submitted one by one because the corrected evals already exist.

## Transfer analyses (stage 10)
| Script | Question | Output |
| --- | --- | --- |
| `source_baseline_fullsrc.py` | Does XGBoost trained on the five source regions' labels (alone, or pooled with the held-out region's) match the embedding? | `preds_source_{region}_msfix.npz` |
| `history_baseline_fullsrc.py` | Does the embedding beat the encoder's 12-month event history given as plain counts (event, sub-event and actor types, month offsets; actor names left out)? | `preds_history_{region}_msfix.npz` |
| `transfer_eval_region_fullpreds.py` with `EMB_ONLY=1` | Saves embeddings (pretrained and random-weight) for the analyses below | `emb_region_{tag}[_rand].npz` |
| `transfer_analyses_fullsrc.py` | Where the gain concentrates (decomposition), unseen-actor share vs gain, linear probes (pretrained vs random), CKA across encoders | `transfer_{decomp,novelty,probes,cka}_*.csv` |
| `bootstrap_ci_fullsrc.py` (`BOOT_COMPS=src_only,src_local,history`) | Intervals for base + embedding minus each baseline | `bootstrap_ci_M_fullsrc_{unit}_msfix_xfer.csv` |

Tests without data: `pipeline/tests/test_msfix_block.py`, `pipeline/tests/test_transfer_analyses.py`.
