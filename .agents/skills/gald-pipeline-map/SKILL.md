---
name: gald-pipeline-map
description: >-
  Provides exact function-to-line-number maps, default configuration thresholds,
  IP3 paired background classification logic, and output TSV schemas for the
  active GALD proteomics pipeline under scripts/HPC_scripts/. Use this skill
  before reading or editing master_analytical_modules.py,
  plot_significant_hits_boxplots.py, main.py, data handlers, or loaders.
---

# GALD Pipeline Code Map

Open only the specific line ranges listed below instead of reading full files.

## Function & Line-Number Index

### `scripts/HPC_scripts/main.py` (356 L)
| Symbol / Block | Line(s) | Notes |
|---|---|---|
| Config & thresholds | L34–62 | Feature flags, cutoffs, `OUT_DIR`, `CACHE_DIR`, `FP_NO_MBR_R6_DIR`, `EXCLUDED_SAMPLES` |
| `_load_fp_no_mbr_r6_prot` | L65 | Loads dedicated Run 6 no-MBR FragPipe protein table for IP3 background check |
| `run_engine_pipeline` | L83 | Runs all enabled modules for one engine |

### `scripts/HPC_scripts/helper_functions/master_analytical_modules.py` (1,862 L)
| Function | Line | Purpose |
|---|---|---|
| `_compute_gald_intensity_stats` | L34 | GALD intensity percentiles/z-stats for exclusive detector |
| `detect_high_intensity_exclusive` | L99 | High-intensity GALD-exclusive hit detector |
| `run_limma_r` | L240 | Calls `Rscript` for unpaired `limma` moderated t-test |
| `analyze_volcano` | L297 | Volcano plots + `limma` / imputed stats |
| `analyze_fisher` | L439 | Fisher exact presence/absence test |
| `analyze_pca` | L548 | PCA plots & loadings |
| `_resolve_rf_n_jobs` | L634 | Safe CPU worker selection for Random Forest |
| `analyze_rf` | L647 | Random Forest feature importance |
| `_run_paired_limma_r` | L845 | Calls `Rscript` for paired `limma` (lysate vs. LB) |
| `analyze_background_ttest` | L902 | IP3 paired lysate-vs-LB classification |
| `_exclude_lb_samples` | L1270 | Strips LB controls from peptide DataFrames |
| `export_engine_tables` | L1295 | Exports `*_Enriched_Proteins.txt` per engine |
| `_format_sig_subsets` | L1383 | Formats `Significant_Subsets(MQ|FP)` using `IP1`/`IP2`/`IP3_mother`/`IP3_spouse` |
| `compile_master_summary` | L1392 | Writes `MASTER_Cross_Engine_Summary.tsv` |
| `compile_single_engine_standouts` | L1480 | Writes `MASTER_Single_Engine_Standouts.tsv` |
| `compile_above_avg_fisher_overlap` | L1653 | Cross-engine above-average Fisher overlap summary |
| `compile_high_intensity_exclusive_summary` | L1729 | Cross-engine high-intensity exclusive summary |

### `scripts/HPC_scripts/plot_significant_hits_boxplots.py` (1,413 L)
| Function | Line | Purpose |
|---|---|---|
| `short_bg_label` | L168 | Compact IP3 control badge label |
| `paginate_targets` | L173 | Splits hits into compact multi-protein pages |
| `load_all_targets` | L224 | Loads cross-engine + single-engine TSV targets |
| `build_experiment_wide` | L280 | Builds per-experiment wide log₂ LFQ matrix |
| `prepare_all_experiments` | L329 | Preps IP1/IP2/IP3 wide matrices for MQ & FP |
| `bh_adjust` | L366 | Benjamini–Hochberg adjustment |
| `run_limma_on_log_matrix` | L389 | `Rscript` `limma` wrapper for plotting stats |
| `compute_conventional_stats` | L490 | Per-comparison `log₂FC`, `p_adj`, Fisher `p` |
| `collect_target_stats_tsv` | L576 | Exports plotted statistics TSV |
| `format_bracket_label` | L621 | Formats `log₂FC` / `p_adj` or `Fisher p` bracket text |
| `render_boxplot_grid_page` | L684 | Renders one multi-protein scatter+boxplot page |
| `save_engine_boxplot_outputs` | L970 | Writes PDF + 300 DPI PNG per engine |
| `render_summary_dotplot` | L1036 | 1-page 37-protein summary dot-plot + IP3 strip |
| `main` | L1283 | CLI entrypoint (incl. `--include-skp1`) |

### Data Handlers, Loaders & Utilities
- `scripts/HPC_scripts/helper_functions/master_data_handlers.py` (275 L):
  `_cache_has_subject_id` (L23), `_ensure_feature_ids_resolved` (L32), `get_fragpipe_imms_datasets` (L48), `get_maxquant_datasets` (L89), `get_gald_peptide_interval` (L127), `build_four_subsets` (L142), `_select_representative_protein_groups` (L151), `prep_wide_df` (L203), `impute_perseus` (L249).
- `scripts/HPC_scripts/helper_functions/feature_id_utils.py` (135 L):
  `extract_leading_gene` (L16), `extract_leading_protein_id` (L29), `normalize_leading_genes` (L75), `normalize_leading_protein_ids` (L85), `resolve_feature_gene_ids` (L95).
- `scripts/HPC_scripts/helper_functions/load_maxQuant_proteomic_data.py` (281 L):
  `find_maxquant_txt_dir` (L16), `_extract_sample_id` (L41), `_extract_subject_map` (L63), `load_maxQuant_proteomic_data` (L85).
- `scripts/HPC_scripts/helper_functions/load_fragPipe_proteomic_data.py` (243 L):
  `_filter_contaminants_and_decoys` (L16), `_extract_subject_map` (L38), `load_fragPipe_proteomic_data` (L60).
- `scripts/HPC_scripts/fill_enriched_summary_table.py` (75 L): `summarize_enriched_table` (L23).
- `scripts/HPC_scripts/summary_results.py` (76 L): cache depth stats script.
- `scripts/HPC_scripts/plot_pca_grid.py` (597 L): single-page 2×3 PCA grid (MaxQuant vs. FragPipe across IP1–IP3; PDF + 300 DPI PNG + summary TSV).
- `scripts/HPC_scripts/plot_volcano_grid.py` (712 L): single-page 2×4 observed-only `limma` volcano grid (MaxQuant vs. FragPipe across `IP1`/`IP2`/`IP3_mother`/`IP3_spouse`; PDF + 300 DPI PNG + summary TSV).
- `scripts/HPC_scripts/inspect_skp1.py` (3,458 L) — raw-first forensic peptide/PSM validator (`SKP1` or `--gene`):
  `fisher_exact_2x2` (L296), `exact_mcnemar_binomial` (L332), `load_reference_sequence` (L364), `insilico_tryptic_digest` (L418), `map_peptide_to_reference` (L518), `calc_sequence_coverage` (L616), `evaluate_coverage_expectation` (L667), `row_matches_target` (L751), `extract_mq_sample_id` (L817), `extract_fp_sample_id` (L887), `load_annotation_map` (L942), `stream_filter_tsv` (L990), `parse_raw_maxquant` (L1129), `parse_raw_fragpipe` (L1617), `parse_pkl_fallback` (L2184), `compute_coverage_row` (L2349), `compute_fisher_and_mbr_rows` (L2444), `evaluate_forensic_scorecard` (L2587), `render_markdown_report` (L2928), `render_diagnostic_figure` (L3050), `run_forensic_analysis` (L3297).

## Key Thresholds & IP3 Background Logic

- **Defaults (`main.py`):** `USE_FDR=True`, `P_CUTOFF=0.05`, `LOG2FC_CUTOFF=1.0`, `LIMMA_MIN_OBS_PER_GROUP=2`, `GLOBAL_SEED=42`.
- **High-intensity exclusive (`main.py`):** `HIGH_INT_MIN_GALD_DET=2`, `HIGH_INT_MAX_CTRL_DET=1`, `HIGH_INT_PCT_CUTOFF=90.0`, `HIGH_INT_Z_CUTOFF=2.0`.
- **IP3 paired background (`analyze_background_ttest`):** Runs paired `limma` (or two-sided binomial fallback when `< 2` complete pairs) separately in GALD (`n=14` pairs) and non-GALD (`n=27` pairs).
  - `Not evaluated`: absent from the IP3 background dataset (or failed evaluation).
  - `Low detection (absent in negative controls)`: detected in lysate only, with no significant paired/binomial enrichment over LB.
  - `Liver-enriched in GALD only` vs. `Liver-enriched (GALD & non-GALD)`: account for `n=14` vs. `n=27` power asymmetry and potential baseline LB carryover when interpreting.

## Key Output Files (`OUT_DIR = ../plots/mq_vs_fragpipe_comparison`)

- `MASTER_Cross_Engine_Summary.tsv` — Cross-engine hits replicated across `>= 2` runs.
- `MASTER_Single_Engine_Standouts.tsv` — Engine-specific hits replicated across `>= 2` runs.
- `MaxQuant_Enriched_Proteins.txt`, `FragPipe_IMMS_Enriched_Proteins.txt` — Per-engine enriched tables.
- `Summary_Enriched_Table_*.tsv` — **Only updated when `fill_enriched_summary_table.py` is re-run manually after `main.py`.**
