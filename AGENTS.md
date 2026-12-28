# GALD Proteomic IP Analysis — Agent Guide

Concise map and invariants for AI assistants working in this repository. Keep context lean: only inspect files listed under **Active Files** unless the user explicitly asks otherwise.

## Active Files Only (Primary Scope)

All active pipeline code lives under `scripts/HPC_scripts/` (NOT at repo root):

- `scripts/HPC_scripts/main.py` (356 L) — Master MaxQuant vs. FragPipe orchestrator.
- `scripts/HPC_scripts/helper_functions/feature_id_utils.py` (135 L) — Leading gene symbol + normalized leading UniProt Protein ID fallback.
- `scripts/HPC_scripts/helper_functions/load_maxQuant_proteomic_data.py` (281 L) — MaxQuant `proteinGroups.txt`/`peptides.txt` loader.
- `scripts/HPC_scripts/helper_functions/load_fragPipe_proteomic_data.py` (243 L) — FragPipe IM-MS `combined_protein.tsv`/`combined_peptide.tsv` loader.
- `scripts/HPC_scripts/helper_functions/master_data_handlers.py` (275 L) — `.pkl` cache loader, subset builder, representative protein-group selector, Perseus imputation.
- `scripts/HPC_scripts/helper_functions/master_analytical_modules.py` (1,862 L) — Statistical tests (`limma`, Fisher, PCA, RF, IP3 paired background) & master summaries.
- `scripts/HPC_scripts/helper_functions/summary_results.py` (76 L) — PG/feature/gene/peptide depth counts from `.pkl` caches.
- `scripts/HPC_scripts/fill_enriched_summary_table.py` (75 L) — Post-run summarizer (**must be run manually after `main.py`**).
- `scripts/HPC_scripts/inspect_skp1.py` (3,458 L) — Raw-first forensic peptide-to-PSM-to-PG validator (`SKP1` or `--gene`; 7-pillar scorecard, 4-tier Fisher, MS/MS vs. MBR, coverage expectations).
- `scripts/HPC_scripts/plot_significant_hits_boxplots.py` (1,413 L) — Compact publication boxplots & 37-protein summary dot-plot.
- `scripts/HPC_scripts/plot_pca_grid.py` (597 L) — Single-page 2×3 PCA grid (Row 1: MaxQuant IP1–IP3; Row 2: FragPipe IP1–IP3).
- `scripts/HPC_scripts/plot_volcano_grid.py` (712 L) — Single-page 2×4 observed-only `limma` volcano grid (MaxQuant vs. FragPipe across all 4 pairwise comparisons).
- `annotation_folder/experiment_annotation_run{4_R876,5_R1101,6_R1344}.tsv` — Sample annotations for IP1–IP3.

## Ignore / Legacy Files

DO NOT read, search, or edit these unless explicitly requested:

- `scripts/HPC_scripts/helper_functions/manage_datasets.py` — Explicitly excluded by owner; legacy only.
- `helper_functions/` at repo root — Outdated duplicates + `__pycache__`; unused by `main.py`.
- `scripts/*.ipynb` (9.7 MB notebooks) and `scripts/github_volcanoplot.py`.
- Legacy standalone scripts in `scripts/HPC_scripts/`: `ANOVA.py`, `heatmap.py`, `ig_target_verification.py`, `multivariate.py`, `presence_absence.py`, `random_forest.py`, `random_forest_MaxQuant.py`, `random_forest_MaxQuant_with_missing_file_bypass.py`, `removed_background_run6_volcanoplot.py`, `verify_batch_bias.py`, `volcano_plots.py`.
- `annotation_folder/experiment_annotation_run3_R848.tsv` — Plasma-only run, not IP1–IP3.
- `other/` — 701 KB GO mapping TSV.
- `healthTech_HPC` / `healthTech_HPC.pub` — SSH keys; **never read or print**.

## Core Study & Pipeline Invariants

- **3 IP experiments → 4 pairwise comparisons:**
  - `IP1` (`R4_GALD_vs_Healthy`, Run 4 `R876`)
  - `IP2` (`R5_GALD_vs_Spouse`, Run 5 `R1101`)
  - `IP3_mother` (`R6_GALD_vs_Healthy`, Run 6 `R1344`)
  - `IP3_spouse` (`R6_GALD_vs_Spouse`, Run 6 `R1344`)
- **Cross-run replication rule:** Requires `>= 2` independent runs; **Run 6 counts as 1 run** (not 2), even though it yields two control subsets.
- **Sample exclusions & pairing:** Exclude IVIG-treated outlier `sample_14` (and paired LB control `sample_56` in Run 6). Run 6 paired lysis-buffer (LB) controls map strictly via `sample_k <-> sample_(k+42)`.
- **Search engines:** MaxQuant (MBR ON) vs. FragPipe IM-MS (MBR ON for main analyses; dedicated **no-MBR** `FP_NO_MBR_R6_DIR` for the IP3 background check).
- **Feature IDs:** Leading gene symbol, falling back to normalized leading UniProt accession (strips `sp|`/`tr|` prefixes and isoform `-N` suffixes via `feature_id_utils.py`).
- **`"valid detections"` definition:** Count of samples with positive LFQ intensity (`> 0`, stored internally under column `'Razor Intensity'`), **NOT** peptide count. Representative protein groups per feature ID are selected by highest valid detections, tie-broken by mean raw intensity.
- **Post-run caveat:** `main.py` does NOT call `fill_enriched_summary_table.py`; run it manually after `main.py` or `Summary_Enriched_Table_*.tsv` will remain stale.

## Environment & Verification Rules

- Raw MS datasets and `.pkl` caches (`../cache_master_pipeline`) reside on the DTU HPC only, not in this repo.
- In minimal/offline sandboxes lacking `pandas`/`numpy`/`matplotlib`/`Rscript`, verify Python changes via `python3 -m py_compile` plus pure-Python/AST unit tests in a temporary/scratch directory. Do **not** retry `pip`/`uv` installs when offline.

## Terminology & Plotting Conventions

- Use `"unaffected mothers"` (not `"healthy mothers"` or `"normal mothers"`), `"GALD spouses"`, and `"IP1"` / `"IP2"` / `"IP3_mother"` / `"IP3_spouse"`. Avoid raw internal identifiers (`R4`/`R5`/`R6`, `'Razor Intensity'`) in user-facing titles/text.
- Plots: conventional statistics only (no CoDA/CLR); separate independent y-axes per IP run (LFQ is not comparable across runs); label effect size as `log₂FC` (mean observed log₂ LFQ difference — never `limma Δ=`); label BH-adjusted `limma` *p*-value as `p_adj` (never `FDR=` or `q=`); show Fisher `p` on brackets only when `limma` has `< 2` obs/group; include `k/n` sample-presence badges inside boxplots; prefer compact multi-protein layouts.

## Token-Saving Navigation

Before reading `master_analytical_modules.py` (1,862 L) or `plot_significant_hits_boxplots.py` (1,413 L), read `.agents/skills/gald-pipeline-map/SKILL.md` for exact function line ranges and open only the needed slice.
