#!/usr/bin/env python3
"""
Compact Publication-Ready Figures for Cross-Engine and Single-Engine Significant Hits.

Produces conventional-statistics plots with scientifically intuitive notation:
  - log2FC: difference in mean observed log2 LFQ intensity (GALD mothers minus control)
  - p_adj:  Benjamini-Hochberg adjusted p-value from empirical Bayes limma (n >= 2/group)
  - Fisher p: one-sided Fisher's exact test on sample presence (GALD > control)
  - Independent y-axes per experiment (IP1, IP2, IP3) because LFQ intensities are not
    directly comparable across runs.
  - Explicit presence badges (e.g., 3/14) inside every boxplot column.

Outputs (written under --out-dir, default ../plots/mq_vs_fragpipe_comparison):
  1. Cross-engine reproducible hits (1 compact page per engine, 6 rows x 3 experiments):
       - CrossEngine_Hits_Boxplots_MaxQuant.{pdf,png}
       - CrossEngine_Hits_Boxplots_FragPipe.{pdf,png}
  2. Single-engine standouts (compact Supplementary PDF per engine, 4-6 proteins/page):
       - SingleEngine_Standouts_Boxplots_MaxQuant.pdf
       - SingleEngine_Standouts_Boxplots_FragPipe.pdf
  3. Standalone SKP1 figures (1-row PDF + 300 DPI PNG per engine):
       - SKP1_Boxplots_MaxQuant.{pdf,png}
       - SKP1_Boxplots_FragPipe.{pdf,png}
  4. Combined 1-page summary dot-plot of all 37 significant hits across both engines
     with IP3 negative-control status strips:
       - All37_Significant_Hits_Summary_DotPlot.{pdf,png}
  5. Tidy statistics table:
       - Candidate_Hits_Conventional_Stats.tsv

Usage (from scripts/HPC_scripts/ or HPC data_analysis/ directory):
    python plot_significant_hits_boxplots.py
    python plot_significant_hits_boxplots.py --include-skp1
    python plot_significant_hits_boxplots.py --set cross
    python plot_significant_hits_boxplots.py --set skp1
    python plot_significant_hits_boxplots.py --set dotplot
    python plot_significant_hits_boxplots.py --genes C4BPA CP SKP1 CAT
    python plot_significant_hits_boxplots.py --no-lb
"""

import argparse
import hashlib
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Force headless backend on HPC

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import fisher_exact, mannwhitneyu, ttest_ind

from helper_functions.master_analytical_modules import _LIMMA_R_SCRIPT, run_limma_r
from helper_functions.master_data_handlers import (
    _select_representative_protein_groups,
    get_fragpipe_imms_datasets,
    get_maxquant_datasets,
    resolve_feature_gene_ids,
)

# ==========================================
# CONFIGURATION & PALETTES
# ==========================================
CACHE_DIR = Path("../cache_master_pipeline")
OUT_DIR = Path("../plots/mq_vs_fragpipe_comparison")
RSCRIPT_BIN = "Rscript"
GLOBAL_SEED = 42
MIN_OBS_PER_GROUP = 2
EXCLUDED_SAMPLES = {"sample_14", "sample_56"}

DEFAULT_CROSS_ENGINE_GENES = ["C4BPA", "CP", "RSU1", "CAT", "CORO1A", "TAGLN2"]
DEFAULT_SINGLE_ENGINE_GENES = [
    "UGP2", "SKP1", "CA1", "TKT", "F11", "FAH", "ITIH4", "ACTR3", "KLKB1", "PON1",
    "C2", "TKFC", "PDHX", "FCN3", "C1R", "MUC5AC", "KCTD12", "IGHM", "HP", "CFD",
    "PLEK", "S100A9", "CD5L", "VASP", "GGT7", "C4A", "JCHAIN", "HPR", "LRG1", "RARRES2",
    "OLA1",
]

COHORT_COLORS = {
    "GALD": "#C0392B",
    "Healthy donor": "#2E86AB",
    "GALD_spouse": "#2E8B57",
    "GALD (LB)": "#E67E22",
    "Non-GALD (LB)": "#7F8C8D",
}

COHORT_LABELS = {
    "GALD": "GALD\nmothers",
    "Healthy donor": "Unaffected\nmothers",
    "GALD_spouse": "GALD\nspouses",
    "GALD (LB)": "GALD\nneg. ctrl",
    "Non-GALD (LB)": "Non-GALD\nneg. ctrl",
}

COHORT_LEGEND_LABELS = {
    "GALD": "GALD mothers (n=14)",
    "Healthy donor": "Unaffected mothers (n=15)",
    "GALD_spouse": "GALD spouses (n=12)",
    "GALD (LB)": "GALD negative control (n=14)",
    "Non-GALD (LB)": "Non-GALD negative control (n=27)",
}

SHORT_BG_LABELS = {
    "Buffer-Enriched Contaminant / Carryover (LB > Liver)": "Plasma carryover (Neg. ctrl > Liver)",
    "Contaminant / Carryover (Not Enriched Over LB)": "Carryover (not liver-enriched)",
    "Liver-Enriched (GALD & Non-GALD)": "Liver-enriched (both groups)",
    "Liver-Enriched in GALD Only": "Liver-enriched (GALD only)",
    "Liver-Enriched in Non-GALD Only": "Liver-enriched (non-GALD only)",
    "Low Detection (Absent in LB)": "Low detection (0 in controls)",
    "Not Evaluated": "Not detected in IP3",
}

BG_COLORS = {
    "Liver-enriched (GALD only)": "#1B9E77",
    "Liver-enriched (both groups)": "#2B8CBE",
    "Liver-enriched (non-GALD only)": "#A6BDDB",
    "Plasma carryover (Neg. ctrl > Liver)": "#D95F02",
    "Carryover (not liver-enriched)": "#FDBF6F",
    "Low detection (0 in controls)": "#BDBDBD",
    "Not detected in IP3": "#F0F0F0",
}

BG_LEGEND_ORDER = [
    "Liver-enriched (GALD only)",
    "Liver-enriched (both groups)",
    "Liver-enriched (non-GALD only)",
    "Plasma carryover (Neg. ctrl > Liver)",
    "Carryover (not liver-enriched)",
    "Low detection (0 in controls)",
    "Not detected in IP3",
]

ENGINE_SPECS = [
    ("MaxQuant", "MaxQuant"),
    ("FragPipe_IMMS", "FragPipe"),
]

EXP_SPECS = [
    ("IP1", "IP1: GALD vs. unaffected mothers", ["GALD", "Healthy donor"]),
    ("IP2", "IP2: GALD vs. GALD spouses", ["GALD", "GALD_spouse"]),
    ("IP3", "IP3: All cohorts & matched negative controls", ["GALD", "Healthy donor", "GALD_spouse"]),
]

COMPARISONS_BY_EXP = {
    "IP1": [("IP1", "GALD", "Healthy donor")],
    "IP2": [("IP2", "GALD", "GALD_spouse")],
    "IP3": [
        ("IP3_mother", "GALD", "Healthy donor"),
        ("IP3_spouse", "GALD", "GALD_spouse"),
    ],
}

DOTPLOT_COLS = [
    ("IP1", "IP1", "IP1"),
    ("IP2", "IP2", "IP2"),
    ("IP3", "IP3_mother", "IP3\n(mother)"),
    ("IP3", "IP3_spouse", "IP3\n(spouse)"),
]


# ==========================================
# TARGET LOADING & PAGINATION
# ==========================================
def short_bg_label(raw_status: str) -> str:
    s = str(raw_status).strip()
    return SHORT_BG_LABELS.get(s, s if s and s.lower() != "nan" else "Not detected in IP3")


def paginate_targets(targets: list[dict], max_per_page: int = 6) -> list[list[dict]]:
    """Split a target list into balanced pages of size <= max_per_page (no orphan 1-row pages)."""
    n = len(targets)
    if n == 0:
        return []
    if n <= max_per_page:
        return [list(targets)]
    n_pages = math.ceil(n / max_per_page)
    base, rem = divmod(n, n_pages)
    pages = []
    idx = 0
    for p in range(n_pages):
        size = base + (1 if p < rem else 0)
        pages.append(list(targets[idx:idx + size]))
        idx += size
    return pages


def _read_master_targets(tsv_path: Path, category_label: str, fallback_genes: list[str]) -> list[dict]:
    """Load targets and IP3 control classifications from MASTER_*.tsv with clean V5 fallback."""
    if tsv_path.exists():
        df = pd.read_csv(tsv_path, sep="\t")
        if "Gene" in df.columns and not df.empty:
            targets = []
            for _, row in df.iterrows():
                gene = str(row["Gene"]).strip()
                if not gene or gene.lower() in {"nan", "none", "na"}:
                    continue
                targets.append({
                    "Gene": gene,
                    "Category": category_label,
                    "Standout_Engine": str(row.get("Standout_Engine", "Both Engines")).strip(),
                    "BG_MQ": short_bg_label(row.get("Background_Status(MQ)", "Not Evaluated")),
                    "BG_FP": short_bg_label(row.get("Background_Status(FP)", "Not Evaluated")),
                })
            print(f"Loaded {len(targets)} targets from {tsv_path.name}")
            return targets

    print(f"Warning: {tsv_path} not found; using built-in V5 fallback list ({len(fallback_genes)} genes).")
    return [
        {
            "Gene": g,
            "Category": category_label,
            "Standout_Engine": "Unknown",
            "BG_MQ": "Not detected in IP3",
            "BG_FP": "Not detected in IP3",
        }
        for g in fallback_genes
    ]


def load_all_targets(out_dir: Path) -> tuple[list[dict], list[dict]]:
    cross = _read_master_targets(
        out_dir / "MASTER_CrossEngine_Relevant_Proteins.tsv",
        "Cross-engine reproducible hit",
        DEFAULT_CROSS_ENGINE_GENES,
    )
    single = _read_master_targets(
        out_dir / "MASTER_SingleEngine_Standouts.tsv",
        "Single-engine standout",
        DEFAULT_SINGLE_ENGINE_GENES,
    )
    return cross, single


# ==========================================
# DATA & COHORT PREPARATION
# ==========================================
def _extract_sample_num(s_name: str) -> int | None:
    cleaned = str(s_name).lower().replace("sample_", "").replace("sample", "").strip()
    m = re.search(r"(\d+)", cleaned)
    return int(m.group(1)) if m else None


def _normalize_group(grp_val) -> str:
    s = str(grp_val).strip()
    up = s.upper()
    if "SPOUSE" in up:
        return "GALD_spouse"
    if "HEALTHY" in up or "DONOR" in up or "CTRL" in up or "NORMAL" in up:
        return "Healthy donor"
    if "GALD" in up and "NON" not in up:
        return "GALD"
    return s


def _is_lb_sample(sample_val, sample_type_val=None) -> bool:
    if sample_type_val is not None and pd.notna(sample_type_val):
        st = str(sample_type_val).strip().lower()
        if "buffer" in st or st == "lb" or " lb" in st or "_lb" in st:
            return True
        if "liver" in st or "lysate" in st:
            return False
    low = str(sample_val).strip().lower()
    if "_lb" in low or "buffer" in low or low.endswith("lb"):
        return True
    s_num = _extract_sample_num(sample_val)
    return s_num is not None and 43 <= s_num <= 84


def _get_quant_col(df: pd.DataFrame) -> str:
    for col in ("Razor Intensity", "MaxLFQ Intensity", "Intensity"):
        if col in df.columns:
            return col
    raise KeyError(f"No recognized LFQ intensity column in {list(df.columns)}")


def build_experiment_wide(prot_df: pd.DataFrame, separate_lb: bool = False) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Build a representative-protein-group wide matrix (Gene x Sample, positive LFQ with NaN
    for missing/zero) and return exact sample-list denominators per cohort from ALL samples
    in the input table (even when a protein has 0 detections in a cohort).
    """
    if prot_df is None or prot_df.empty:
        return pd.DataFrame(), {}

    quant_col = _get_quant_col(prot_df)
    df = prot_df.copy()
    df["Sample"] = df["Sample"].astype(str).str.strip()
    df = df[~df["Sample"].isin(EXCLUDED_SAMPLES)].copy()
    if df.empty:
        return pd.DataFrame(), {}

    df["Group_Norm"] = df["Group"].map(_normalize_group) if "Group" in df.columns else "Unknown"
    st_vals = df["Sample_type"] if "Sample_type" in df.columns else [None] * len(df)
    df["Is_LB"] = [_is_lb_sample(s, st) for s, st in zip(df["Sample"], st_vals)]

    if separate_lb:
        df["Cohort_Key"] = np.where(
            df["Is_LB"],
            np.where(df["Group_Norm"] == "GALD", "GALD (LB)", "Non-GALD (LB)"),
            df["Group_Norm"],
        )
    else:
        df["Cohort_Key"] = df["Group_Norm"]

    uniq_meta = df[["Sample", "Cohort_Key"]].drop_duplicates("Sample")
    cohort_samples: dict[str, list[str]] = {}
    for c_key, grp in uniq_meta.groupby("Cohort_Key"):
        cohort_samples[str(c_key)] = sorted(grp["Sample"].tolist())

    df_clean = resolve_feature_gene_ids(df, inplace=False)
    df_clean = df_clean.dropna(subset=["Gene"]).copy()
    df_clean[quant_col] = pd.to_numeric(df_clean[quant_col], errors="coerce")

    wide_raw = _select_representative_protein_groups(df_clean, quant_col, sample_col="Sample")
    all_samples = sorted(uniq_meta["Sample"].tolist())
    if not wide_raw.empty:
        wide_raw = wide_raw.reindex(columns=all_samples)
        wide_raw = wide_raw.where(wide_raw > 0)
    else:
        wide_raw = pd.DataFrame(columns=all_samples)

    return wide_raw, cohort_samples


def prepare_all_experiments(mq_all: dict, fp_all: dict) -> dict:
    """Build strictly separated per-engine, per-experiment LFQ matrices."""
    raw_sources = {
        ("MaxQuant", "IP1"): (mq_all["run4_no_LB"]["prot"], None),
        ("MaxQuant", "IP2"): (mq_all["run5_no_LB"]["prot"], None),
        ("MaxQuant", "IP3"): (mq_all["run6_no_LB"]["prot"], mq_all["run6_with_LB"]["prot"]),
        ("FragPipe_IMMS", "IP1"): (fp_all["run4"]["prot"], None),
        ("FragPipe_IMMS", "IP2"): (fp_all["run5"]["prot"], None),
        ("FragPipe_IMMS", "IP3"): (fp_all["run6_no_LB"]["prot"], fp_all["run6_with_LB"]["prot"]),
    }

    exp_data = {}
    for (eng_key, exp_key), (liv_df, with_lb_df) in raw_sources.items():
        w_liv, c_liv = build_experiment_wide(liv_df, separate_lb=False)

        lb_wide_raw = pd.DataFrame()
        lb_cohorts = {}
        if with_lb_df is not None and not with_lb_df.empty:
            w_all, c_all = build_experiment_wide(with_lb_df, separate_lb=True)
            lb_cohorts = {k: v for k, v in c_all.items() if k.endswith("(LB)")}
            lb_cols = [s for lst in lb_cohorts.values() for s in lst if s in w_all.columns]
            if not w_all.empty and lb_cols:
                lb_wide_raw = w_all[lb_cols].copy()

        exp_data[(eng_key, exp_key)] = {
            "liver_wide_raw": w_liv,
            "liver_cohorts": c_liv,
            "lb_wide_raw": lb_wide_raw,
            "lb_cohorts": lb_cohorts,
        }

    return exp_data


# ==========================================
# CONVENTIONAL STATISTICS
# ==========================================
def bh_adjust(pvals) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (p_adj) preserving NaNs and monotonicity."""
    arr = np.asarray(pvals, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    valid_mask = np.isfinite(arr)
    n_valid = int(valid_mask.sum())
    if n_valid == 0:
        return out

    valid_p = np.clip(arr[valid_mask], 0.0, 1.0)
    order = np.argsort(valid_p)
    ranked_p = valid_p[order]
    ranks = np.arange(1, n_valid + 1, dtype=float)
    adj = ranked_p * (n_valid / ranks)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)

    restored = np.empty(n_valid, dtype=float)
    restored[order] = adj
    out[valid_mask] = restored
    return out


def run_limma_on_log_matrix(
    log_df: pd.DataFrame,
    c_samps: list[str],
    k_samps: list[str],
    min_obs_per_group: int = MIN_OBS_PER_GROUP,
    rscript_bin: str = RSCRIPT_BIN,
    label: str = "limma",
) -> pd.DataFrame:
    """
    Run Bioconductor limma (lmFit + eBayes) on an already log2-transformed matrix.
    Falls back to Welch's two-sample t-test + BH-adjusted p-value if Rscript is absent.
    """
    if log_df is None or log_df.empty or len(c_samps) < 2 or len(k_samps) < 2:
        return pd.DataFrame()

    all_samps = list(c_samps) + list(k_samps)
    mat_df = log_df[all_samps].apply(pd.to_numeric, errors="coerce")

    n_c_obs = mat_df[c_samps].notna().sum(axis=1)
    n_k_obs = mat_df[k_samps].notna().sum(axis=1)
    keep = (n_c_obs >= min_obs_per_group) & (n_k_obs >= min_obs_per_group)
    if not keep.any():
        return pd.DataFrame()

    kept_df = mat_df.loc[keep]

    if shutil.which(rscript_bin) is not None:
        meta_df = pd.DataFrame({
            "Sample": all_samps,
            "Group": (["GALD"] * len(c_samps)) + (["Control"] * len(k_samps)),
        })
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                expr_path = tmp / "expr_log2.tsv"
                meta_path = tmp / "meta.tsv"
                out_path = tmp / "limma_out.tsv"
                script_path = tmp / "run_limma.R"

                kept_df.to_csv(expr_path, sep="\t", na_rep="NA", index_label="Gene")
                meta_df.to_csv(meta_path, sep="\t", index=False)
                script_path.write_text(_LIMMA_R_SCRIPT, encoding="utf-8")

                proc = subprocess.run(
                    [rscript_bin, str(script_path), str(expr_path), str(meta_path), str(out_path)],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"exit {proc.returncode}: {proc.stderr.strip()}")
                res_df = pd.read_csv(out_path, sep="\t")
                res_df["Method"] = "limma"
                res_df["n_GALD_obs"] = res_df["Gene"].map(n_c_obs.to_dict()).astype(int)
                res_df["n_Ctrl_obs"] = res_df["Gene"].map(n_k_obs.to_dict()).astype(int)
                return res_df.dropna(subset=["Log2FC", "p_value", "FDR"]).set_index("Gene")
        except Exception as exc:
            print(f"    Warning: R limma failed for {label} ({exc}); falling back to Welch t-test + BH p_adj.")
    else:
        print(f"    Warning: '{rscript_bin}' not found for {label}; falling back to Welch t-test + BH p_adj.")

    rows = []
    c_mat = kept_df[c_samps].to_numpy(dtype=float)
    k_mat = kept_df[k_samps].to_numpy(dtype=float)
    for i, gene in enumerate(kept_df.index):
        cv = c_mat[i][np.isfinite(c_mat[i])]
        kv = k_mat[i][np.isfinite(k_mat[i])]
        fc = float(cv.mean() - kv.mean())
        if len(cv) >= 2 and len(kv) >= 2:
            if np.std(cv) == 0.0 and np.std(kv) == 0.0:
                p_val = 1.0 if fc == 0.0 else 0.0
            else:
                _, p_val = ttest_ind(cv, kv, equal_var=False)
                p_val = float(p_val) if np.isfinite(p_val) else np.nan
        else:
            p_val = np.nan
        rows.append({
            "Gene": gene,
            "Log2FC": fc,
            "p_value": p_val,
            "n_GALD_obs": len(cv),
            "n_Ctrl_obs": len(kv),
            "Method": "Welch_fallback",
        })

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        return out_df
    out_df["FDR"] = bh_adjust(out_df["p_value"].to_numpy(dtype=float))
    return out_df.dropna(subset=["Log2FC", "p_value", "FDR"]).set_index("Gene")


def _safe_fisher_greater(c_det: int, n_c: int, k_det: int, n_k: int) -> float:
    if n_c <= 0 or n_k <= 0:
        return np.nan
    total_pos = c_det + k_det
    if total_pos <= 0 or total_pos >= (n_c + n_k):
        return 1.0
    _, p_val = fisher_exact([[c_det, n_c - c_det], [k_det, n_k - k_det]], alternative="greater")
    return float(p_val)


def compute_conventional_stats(
    wide_raw: pd.DataFrame,
    c_samps: list[str],
    k_samps: list[str],
    rscript_bin: str = RSCRIPT_BIN,
    label: str = "conv",
) -> pd.DataFrame:
    """Compute observed-only limma (log2FC, p, p_adj), Fisher's exact test, Welch t-test, and MWU."""
    if wide_raw is None or wide_raw.empty:
        return pd.DataFrame()

    if shutil.which(rscript_bin) is not None:
        try:
            limma_raw = run_limma_r(
                wide_raw, c_samps, k_samps,
                min_obs_per_group=MIN_OBS_PER_GROUP,
                rscript_bin=rscript_bin,
            )
            limma_df = limma_raw.set_index("Gene") if (limma_raw is not None and not limma_raw.empty) else pd.DataFrame()
            if not limma_df.empty:
                limma_df["Method"] = "limma"
        except Exception as exc:
            print(f"    Warning: run_limma_r failed for {label} ({exc}); falling back to Welch t-test.")
            limma_df = run_limma_on_log_matrix(
                np.log2(wide_raw.where(wide_raw > 0)), c_samps, k_samps,
                min_obs_per_group=MIN_OBS_PER_GROUP, rscript_bin="", label=label,
            )
    else:
        limma_df = run_limma_on_log_matrix(
            np.log2(wide_raw.where(wide_raw > 0)), c_samps, k_samps,
            min_obs_per_group=MIN_OBS_PER_GROUP, rscript_bin=rscript_bin, label=label,
        )

    n_c, n_k = len(c_samps), len(k_samps)
    c_log = np.log2(wide_raw[c_samps].where(wide_raw[c_samps] > 0)).to_numpy(dtype=float)
    k_log = np.log2(wide_raw[k_samps].where(wide_raw[k_samps] > 0)).to_numpy(dtype=float)

    rows = []
    for i, gene in enumerate(wide_raw.index):
        cv = c_log[i][np.isfinite(c_log[i])]
        kv = k_log[i][np.isfinite(k_log[i])]
        c_det, k_det = len(cv), len(kv)
        fish_p = _safe_fisher_greater(c_det, n_c, k_det, n_k)

        if c_det >= 2 and k_det >= 2:
            if np.std(cv) == 0.0 and np.std(kv) == 0.0:
                welch_p = 1.0 if cv.mean() == kv.mean() else 0.0
            else:
                _, welch_p = ttest_ind(cv, kv, equal_var=False)
                welch_p = float(welch_p)
            _, mwu_p = mannwhitneyu(cv, kv, alternative="two-sided", method="auto")
            mwu_p = float(mwu_p)
        else:
            welch_p, mwu_p = np.nan, np.nan

        if not limma_df.empty and gene in limma_df.index:
            lr = limma_df.loc[gene]
            l_fc = float(lr["Log2FC"])
            l_p = float(lr["p_value"])
            l_padj = float(lr["FDR"])
            l_meth = str(lr.get("Method", "limma"))
        else:
            l_fc, l_p, l_padj, l_meth = np.nan, np.nan, np.nan, "not_tested"

        rows.append({
            "Gene": gene,
            "GALD_Det": c_det,
            "GALD_n": n_c,
            "Ctrl_Det": k_det,
            "Ctrl_n": n_k,
            "GALD_Mean_Log2LFQ": float(cv.mean()) if c_det > 0 else np.nan,
            "Ctrl_Mean_Log2LFQ": float(kv.mean()) if k_det > 0 else np.nan,
            "GALD_Median_Log2LFQ": float(np.median(cv)) if c_det > 0 else np.nan,
            "Ctrl_Median_Log2LFQ": float(np.median(kv)) if k_det > 0 else np.nan,
            "Limma_Method": l_meth,
            "Limma_Log2FC": l_fc,
            "Limma_p": l_p,
            "Limma_p_adj": l_padj,
            "Fisher_OneSided_p": fish_p,
            "Welch_Obs_p": welch_p,
            "MWU_Obs_p": mwu_p,
        })

    return pd.DataFrame(rows).set_index("Gene")


def collect_target_stats_tsv(all_targets: list[dict], stats_lookup: dict, out_path: Path):
    rows = []
    seen = set()
    for t in all_targets:
        gene = t["Gene"]
        if gene in seen:
            continue
        seen.add(gene)
        for eng_key, _ in ENGINE_SPECS:
            for exp_key, _, _ in EXP_SPECS:
                for comp_name, _, _ in COMPARISONS_BY_EXP[exp_key]:
                    st_df = stats_lookup.get((eng_key, exp_key, comp_name))
                    if st_df is None or st_df.empty or gene not in st_df.index:
                        continue
                    row = {
                        "Gene": gene,
                        "Category": t["Category"],
                        "Standout_Engine": t["Standout_Engine"],
                        "Engine": eng_key,
                        "Experiment": exp_key,
                        "Comparison": comp_name,
                        "IP3_Control_Status_MQ": t["BG_MQ"],
                        "IP3_Control_Status_FP": t["BG_FP"],
                    }
                    row.update(st_df.loc[gene].to_dict())
                    rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, sep="\t", index=False)
    print(f"Saved stats table: {out_path.resolve()} ({len(out_df)} rows)")


# ==========================================
# FORMATTING & PLOTTING HELPERS
# ==========================================
def _fmt_p(val: float) -> str:
    if val is None or not math.isfinite(val):
        return "NA"
    if val < 1e-4:
        return f"{val:.1e}"
    if val < 0.001:
        return f"{val:.4f}"
    return f"{val:.3f}"


def format_bracket_label(l_fc: float, l_padj: float, f_p: float) -> tuple[str, bool]:
    """Return intuitive scientific bracket text (log2FC, p_adj, Fisher p) and highlight flag."""
    has_limma = (
        l_fc is not None
        and l_padj is not None
        and math.isfinite(l_fc)
        and math.isfinite(l_padj)
    )
    has_fisher = f_p is not None and math.isfinite(f_p)

    if has_limma and has_fisher:
        text = rf"$\log_2\mathrm{{FC}}={l_fc:+.2f},\ p_{{\mathrm{{adj}}}}={_fmt_p(l_padj)}$  |  Fisher $p={_fmt_p(f_p)}$"
    elif has_limma:
        text = rf"$\log_2\mathrm{{FC}}={l_fc:+.2f},\ p_{{\mathrm{{adj}}}}={_fmt_p(l_padj)}$"
    elif has_fisher:
        text = rf"Fisher $p={_fmt_p(f_p)}$"
    else:
        text = "Not detected"

    highlight = bool(
        (has_limma and l_padj < 0.05 and l_fc >= 1.0)
        or (has_fisher and f_p < 0.05)
    )
    return text, highlight


def _deterministic_jitter(key: str, n: int, width: float = 0.16) -> np.ndarray:
    digest = hashlib.md5(key.encode("utf-8")).digest()
    seed = GLOBAL_SEED + int.from_bytes(digest[:4], "little") % 1_000_000
    rng = np.random.default_rng(seed)
    return rng.uniform(-width, width, size=n)


def _draw_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, highlight: bool = False):
    color = "#922B21" if highlight else "#555555"
    lw = 1.2 if highlight else 0.85
    weight = "bold" if highlight else "normal"
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, lw=lw, clip_on=False)
    ax.text(
        0.5 * (x1 + x2),
        y + h * 1.15,
        text,
        ha="center",
        va="bottom",
        fontsize=6.6,
        color=color,
        fontweight=weight,
    )


def _build_boxplot_legend_handles(include_lb: bool) -> list[Patch]:
    cohorts = ["GALD", "Healthy donor", "GALD_spouse"]
    if include_lb:
        cohorts += ["GALD (LB)", "Non-GALD (LB)"]
    return [
        Patch(facecolor=COHORT_COLORS[c], edgecolor=COHORT_COLORS[c], alpha=0.35, label=COHORT_LEGEND_LABELS[c])
        for c in cohorts
    ]


# ==========================================
# 1. COMPACT MULTI-PROTEIN BOXPLOT GRID
# ==========================================
def render_boxplot_grid_page(
    targets: list[dict],
    eng_key: str,
    eng_label: str,
    title: str,
    subtitle: str,
    exp_data: dict,
    stats_lookup: dict,
    include_lb: bool = True,
    divider_before_gene: str | None = None,
) -> plt.Figure:
    """
    Render a compact portrait grid (n_proteins rows x 3 experiment columns) for ONE engine.
    Every panel has its own independent y-axis (LFQ intensities are not comparable across runs)
    and explicit sample-presence badges (k/n) inside each column.
    """
    n_rows = len(targets)
    panel_h = 3.15 if n_rows == 1 else 2.35
    row_gap_in = 0.56
    top_in = 1.48 if subtitle else 1.18
    bot_in = 0.58
    fig_h = n_rows * panel_h + max(n_rows - 1, 0) * row_gap_in + top_in + bot_in
    hspace = (row_gap_in / panel_h) if n_rows > 1 else 0.0
    width_ratios = [1.0, 1.0, 1.85] if include_lb else [1.0, 1.0, 1.35]

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=3,
        figsize=(14.5, fig_h),
        sharey=False,
        squeeze=False,
        gridspec_kw={"width_ratios": width_ratios, "wspace": 0.19, "hspace": hspace},
    )

    fig.suptitle(title, fontsize=14.5, fontweight="bold", y=1.0 - 0.30 / fig_h)
    if subtitle:
        fig.text(
            0.5,
            1.0 - 0.60 / fig_h,
            subtitle,
            ha="center",
            va="center",
            fontsize=9.3,
            color="#444444",
        )

    bg_key = "BG_MQ" if eng_key == "MaxQuant" else "BG_FP"

    for row_idx, t_info in enumerate(targets):
        gene = t_info["Gene"]
        bg_status = t_info.get(bg_key, "Not detected in IP3")
        is_bottom_row = row_idx == n_rows - 1
        is_top_row = row_idx == 0

        for col_idx, (exp_key, exp_col_title, liver_cohorts) in enumerate(EXP_SPECS):
            ax = axes[row_idx, col_idx]
            payload = exp_data.get((eng_key, exp_key))

            cohorts = list(liver_cohorts)
            if exp_key == "IP3" and include_lb and payload is not None and payload.get("lb_cohorts"):
                cohorts += ["GALD (LB)", "Non-GALD (LB)"]

            positions = np.arange(len(cohorts), dtype=float)
            all_vals = []
            cohort_info = []

            for pos, c_key in zip(positions, cohorts):
                is_lb = c_key.endswith("(LB)")
                if payload is None:
                    cohort_info.append({"pos": pos, "c_key": c_key, "vals": np.array([]), "k_det": 0, "n_total": 0})
                    continue
                if is_lb:
                    s_list = payload["lb_cohorts"].get(c_key, [])
                    w_raw = payload["lb_wide_raw"]
                else:
                    s_list = payload["liver_cohorts"].get(c_key, [])
                    w_raw = payload["liver_wide_raw"]

                n_total = len(s_list)
                if not w_raw.empty and gene in w_raw.index and s_list:
                    raw_s = w_raw.loc[gene, s_list]
                    obs_vals = np.log2(raw_s[raw_s.notna() & (raw_s > 0)].to_numpy(dtype=float))
                else:
                    obs_vals = np.array([], dtype=float)

                cohort_info.append({
                    "pos": pos, "c_key": c_key, "vals": obs_vals,
                    "k_det": len(obs_vals), "n_total": n_total,
                })
                if len(obs_vals) > 0:
                    all_vals.extend(obs_vals.tolist())

            if exp_key == "IP3" and include_lb and len(cohorts) == 5:
                ax.axvspan(2.5, 4.60, color="#f3f4f6", zorder=0)
                ax.axvline(2.5, color="#9ca3af", ls="--", lw=0.85, zorder=1)

            if len(all_vals) > 0:
                y_min = float(np.min(all_vals))
                y_max = float(np.max(all_vals))
                span = max(y_max - y_min, 1.5)
            else:
                y_min, y_max, span = 12.0, 20.0, 8.0

            n_brackets = len(COMPARISONS_BY_EXP[exp_key])
            top_pad = (0.37 if n_brackets == 2 else 0.25) * span
            bot_pad = 0.25 * span
            ax.set_ylim(y_min - bot_pad, y_max + top_pad)
            ax.set_xlim(-0.55, len(cohorts) - 0.38)

            badge_y = y_min - 0.125 * span
            for info in cohort_info:
                pos = info["pos"]
                c_key = info["c_key"]
                vals = info["vals"]
                color = COHORT_COLORS[c_key]

                if len(vals) >= 2:
                    ax.boxplot(
                        [vals],
                        positions=[pos],
                        widths=0.52,
                        patch_artist=True,
                        showfliers=False,
                        zorder=2,
                        medianprops=dict(color="#111111", linewidth=1.35),
                        whiskerprops=dict(color=color, linewidth=0.95),
                        capprops=dict(color=color, linewidth=0.95),
                        boxprops=dict(facecolor=color, edgecolor=color, alpha=0.26, linewidth=1.05),
                    )
                elif len(vals) == 1:
                    ax.plot([pos - 0.18, pos + 0.18], [vals[0], vals[0]], color="#111111", lw=1.5, zorder=2)

                if len(vals) > 0:
                    jit = _deterministic_jitter(f"{gene}|{eng_key}|{exp_key}|{c_key}", len(vals))
                    ax.scatter(
                        pos + jit,
                        vals,
                        s=26,
                        color=color,
                        edgecolors="white",
                        linewidths=0.5,
                        alpha=0.88,
                        zorder=4,
                    )
                else:
                    ax.text(
                        pos,
                        0.5 * (y_min + y_max),
                        "ND",
                        ha="center",
                        va="center",
                        fontsize=7.3,
                        color="#888888",
                        fontstyle="italic",
                    )

                ax.text(
                    pos,
                    badge_y,
                    f"{info['k_det']}/{info['n_total']}",
                    ha="center",
                    va="center",
                    fontsize=7.4,
                    fontweight="bold",
                    color="#1f2933",
                    bbox=dict(
                        boxstyle="round,pad=0.20",
                        facecolor=color,
                        edgecolor=color,
                        alpha=0.16,
                        lw=0.65,
                    ),
                    zorder=5,
                )

            if exp_key == "IP3" and include_lb and len(cohorts) == 5:
                ax.text(
                    3.5,
                    y_max + top_pad - 0.03 * span,
                    "Negative control",
                    ha="center",
                    va="top",
                    fontsize=6.8,
                    color="#555555",
                    fontstyle="italic",
                )

            # Statistical comparison brackets
            for b_idx, (comp_name, g_case, g_ctrl) in enumerate(COMPARISONS_BY_EXP[exp_key]):
                x1 = float(cohorts.index(g_case))
                x2 = float(cohorts.index(g_ctrl))
                y_br = y_max + (0.045 + b_idx * 0.145) * span
                h_br = 0.032 * span
                st_df = stats_lookup.get((eng_key, exp_key, comp_name))
                if st_df is None or st_df.empty or gene not in st_df.index:
                    b_txt, hl = "Not detected", False
                else:
                    sr = st_df.loc[gene]
                    l_fc = float(sr["Limma_Log2FC"]) if pd.notna(sr["Limma_Log2FC"]) else np.nan
                    l_padj = float(sr["Limma_p_adj"]) if pd.notna(sr["Limma_p_adj"]) else np.nan
                    f_p = float(sr["Fisher_OneSided_p"]) if pd.notna(sr["Fisher_OneSided_p"]) else np.nan
                    b_txt, hl = format_bracket_label(l_fc, l_padj, f_p)
                _draw_bracket(ax, x1, x2, y_br, h_br, b_txt, highlight=hl)

            ax.set_xticks(positions)
            if is_bottom_row:
                ax.set_xticklabels([COHORT_LABELS[c] for c in cohorts], fontsize=8.1)
            else:
                ax.set_xticklabels([])
                ax.tick_params(axis="x", length=0)

            ax.tick_params(axis="y", labelsize=7.6)
            ax.grid(axis="y", alpha=0.22, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if is_top_row:
                col_hdr = exp_col_title if (exp_key != "IP3" or include_lb) else "IP3: All cohorts (liver lysate)"
                ax.set_title(col_hdr, fontsize=10.3, fontweight="bold", pad=26)

            if col_idx == 0:
                ax.set_ylabel(r"$\log_2$ LFQ intensity", fontsize=8.0, color="#333333")
                status_color = "#1B9E77" if bg_status == "Liver-enriched (GALD only)" else "#555555"
                ax.text(
                    -0.31,
                    0.57,
                    gene,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=10.6,
                    fontweight="bold",
                    color="#111111",
                )
                ax.text(
                    -0.31,
                    0.39,
                    bg_status,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=6.9,
                    color=status_color,
                    fontstyle="italic",
                )

        # Divider line (if requested) is drawn after subplots_adjust below.

    fig.subplots_adjust(left=0.215, right=0.985, top=1.0 - top_in / fig_h, bottom=bot_in / fig_h)

    # Repeat the colored cohort legend bar above every protein row for clarity and easy screenshotting
    handles = _build_boxplot_legend_handles(include_lb=include_lb)
    for row_idx in range(n_rows):
        bbox_left = axes[row_idx, 0].get_position()
        bbox_right = axes[row_idx, -1].get_position()
        x_center = 0.5 * (bbox_left.x0 + bbox_right.x1)
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(x_center, bbox_left.y1 + 0.05 / fig_h),
            ncol=len(handles),
            frameon=False,
            fontsize=8.0,
            columnspacing=1.2,
            handletextpad=0.45,
        )

    # Draw divider line after subplots_adjust so axis coordinates are finalized
    if divider_before_gene:
        for row_idx, t_info in enumerate(targets):
            if t_info["Gene"] == divider_before_gene and row_idx > 0:
                bbox_top = axes[row_idx - 1, 0].get_position()
                bbox_cur = axes[row_idx, 0].get_position()
                y_mid = min(bbox_top.y0 - 0.08 / fig_h, bbox_cur.y1 + 0.36 / fig_h)
                fig.add_artist(
                    Line2D([0.03, 0.985], [y_mid, y_mid], transform=fig.transFigure, color="#666666", ls="--", lw=1.0)
                )

    return fig


def save_engine_boxplot_outputs(
    targets: list[dict],
    stats_lookup: dict,
    exp_data: dict,
    out_dir: Path,
    file_prefix: str,
    title_prefix: str,
    include_lb: bool = True,
    max_per_page: int = 6,
    save_png_single_page: bool = True,
    divider_before_gene: str | None = None,
    group_by_standout_engine: bool = False,
    single_page_subtitle: str = "Individual sample distributions across IP1–IP3 (independent y-axes)",
):
    """Save compact multi-protein boxplot PDFs (and 300 DPI PNGs for single-page figures)."""
    for eng_key, eng_label in ENGINE_SPECS:
        if group_by_standout_engine:
            engine_buckets = [
                ("MaxQuant-only candidates", [t for t in targets if t["Standout_Engine"] == "MaxQuant Only"], 5),
                ("FragPipe-only candidates", [t for t in targets if t["Standout_Engine"] == "FragPipe Only"], 6),
                ("Other standout candidates", [t for t in targets if t["Standout_Engine"] not in {"MaxQuant Only", "FragPipe Only"}], 6),
            ]
            page_specs = []
            for bucket_label, bucket_list, bucket_max in engine_buckets:
                if not bucket_list:
                    continue
                pages = paginate_targets(bucket_list, max_per_page=bucket_max)
                for p_i, page_targets in enumerate(pages, start=1):
                    sub = f"{bucket_label} (page {p_i} of {len(pages)})" if len(pages) > 1 else bucket_label
                    page_specs.append((page_targets, sub))
        else:
            pages = paginate_targets(targets, max_per_page=max_per_page)
            page_specs = [
                (pg, f"Page {i} of {len(pages)}" if len(pages) > 1 else single_page_subtitle)
                for i, pg in enumerate(pages, start=1)
            ]

        if not page_specs:
            continue

        eng_tag = "MaxQuant" if eng_key == "MaxQuant" else "FragPipe"
        pdf_path = out_dir / f"{file_prefix}_{eng_tag}.pdf"
        with PdfPages(pdf_path) as pdf:
            for page_targets, page_sub in page_specs:
                fig = render_boxplot_grid_page(
                    targets=page_targets,
                    eng_key=eng_key,
                    eng_label=eng_label,
                    title=f"{title_prefix} — {eng_label}",
                    subtitle=page_sub,
                    exp_data=exp_data,
                    stats_lookup=stats_lookup,
                    include_lb=include_lb,
                    divider_before_gene=divider_before_gene,
                )
                pdf.savefig(fig)
                if save_png_single_page and len(page_specs) == 1:
                    png_path = out_dir / f"{file_prefix}_{eng_tag}.png"
                    fig.savefig(png_path, dpi=300)
                    print(f"Saved PNG: {png_path.resolve()}")
                plt.close(fig)
        print(f"Saved PDF ({len(page_specs)} page(s)): {pdf_path.resolve()}")


# ==========================================
# 2. ONE-PAGE 37-PROTEIN SUMMARY DOT-PLOT
# ==========================================
def render_summary_dotplot(
    cross_targets: list[dict],
    single_targets: list[dict],
    stats_lookup: dict,
    out_dir: Path,
):
    """Render a compact 1-page summary dot-plot combining all 37 significant hits."""
    mq_only = [t for t in single_targets if t["Standout_Engine"] == "MaxQuant Only"]
    fp_only = [t for t in single_targets if t["Standout_Engine"] == "FragPipe Only"]
    other_single = [t for t in single_targets if t["Standout_Engine"] not in {"MaxQuant Only", "FragPipe Only"}]

    sections = [
        (f"Cross-engine reproducible (n = {len(cross_targets)})", cross_targets),
        (f"MaxQuant-only standouts (n = {len(mq_only)})", mq_only),
        (f"FragPipe-only standouts (n = {len(fp_only)})", fp_only),
    ]
    if other_single:
        sections.append((f"Other standouts (n = {len(other_single)})", other_single))
    sections = [(lbl, lst) for lbl, lst in sections if lst]

    # Build top-to-bottom y-coordinates with clean section gaps
    y_rows = []
    section_headers = []
    cur_y = 0.0
    for s_idx, (sec_label, sec_list) in enumerate(sections):
        if s_idx > 0:
            cur_y -= 1.05
        section_headers.append((cur_y, sec_label))
        cur_y -= 0.72
        for t in sec_list:
            y_rows.append((cur_y, t))
            cur_y -= 1.0

    y_top = 0.75
    y_bot = cur_y + 0.35

    fig = plt.figure(figsize=(13.2, 15.2))
    gs = GridSpec(
        nrows=2,
        ncols=3,
        figure=fig,
        height_ratios=[1.0, 0.145],
        width_ratios=[4.0, 4.0, 1.55],
        wspace=0.14,
        hspace=0.10,
        left=0.105,
        right=0.975,
        top=0.905,
        bottom=0.035,
    )

    ax_mq = fig.add_subplot(gs[0, 0])
    ax_fp = fig.add_subplot(gs[0, 1])
    ax_bg = fig.add_subplot(gs[0, 2])
    ax_leg = fig.add_subplot(gs[1, :])
    ax_leg.axis("off")

    cmap = plt.get_cmap("RdBu_r")
    norm = mcolors.TwoSlopeNorm(vmin=-3.0, vmax=3.0, vcenter=0.0)
    untested_color = "#D5D8DC"

    fig.suptitle(
        f"Summary of all {len(y_rows)} reproducible significant hits across IP1–IP3",
        fontsize=15.0,
        fontweight="bold",
        y=0.962,
    )
    fig.text(
        0.5,
        0.933,
        r"Color = mean $\log_2\mathrm{FC}$ (GALD vs. control)   |   Size = GALD detection fraction   |   "
        r"Thick border = limma $p_{\mathrm{adj}}<0.05$ & $\log_2\mathrm{FC}\geq 1.0$   |   * = Fisher $p<0.05$",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#333333",
    )

    # Alternating subtle row shading and section headers across all 3 aligned panels
    for row_num, (y, _) in enumerate(y_rows):
        if row_num % 2 == 1:
            for ax in (ax_mq, ax_fp, ax_bg):
                ax.axhspan(y - 0.48, y + 0.48, color="#f6f7f9", zorder=0)

    for y_hdr, hdr_txt in section_headers:
        ax_mq.text(-0.55, y_hdr - 0.05, hdr_txt, ha="left", va="center", fontsize=8.9, fontweight="bold", color="#1f2933")
        for ax in (ax_mq, ax_fp, ax_bg):
            ax.axhline(y_hdr - 0.32, color="#cbd5e1", lw=0.8, zorder=1)

    # Draw MQ and FP dot panels
    for ax, (eng_key, eng_label) in zip((ax_mq, ax_fp), ENGINE_SPECS):
        for y, t in y_rows:
            gene = t["Gene"]
            for x_idx, (exp_key, comp_name, _) in enumerate(DOTPLOT_COLS):
                st_df = stats_lookup.get((eng_key, exp_key, comp_name))
                if st_df is None or st_df.empty or gene not in st_df.index:
                    ax.text(x_idx, y, "·", ha="center", va="center", fontsize=11, color="#b0b8c1")
                    continue

                sr = st_df.loc[gene]
                c_det = int(sr["GALD_Det"])
                n_c = max(int(sr["GALD_n"]), 1)
                k_det = int(sr["Ctrl_Det"])
                if c_det == 0 and k_det == 0:
                    ax.text(x_idx, y, "·", ha="center", va="center", fontsize=11, color="#b0b8c1")
                    continue

                l_fc = float(sr["Limma_Log2FC"]) if pd.notna(sr["Limma_Log2FC"]) else np.nan
                l_padj = float(sr["Limma_p_adj"]) if pd.notna(sr["Limma_p_adj"]) else np.nan
                f_p = float(sr["Fisher_OneSided_p"]) if pd.notna(sr["Fisher_OneSided_p"]) else np.nan

                frac = c_det / n_c
                size = 26.0 + 205.0 * frac

                if math.isfinite(l_fc):
                    rgba = cmap(norm(max(-3.0, min(3.0, l_fc))))
                else:
                    rgba = mcolors.to_rgba(untested_color)

                is_limma_sig = math.isfinite(l_padj) and math.isfinite(l_fc) and l_padj < 0.05 and l_fc >= 1.0
                edge_col = "#111111" if is_limma_sig else "#6b7280"
                edge_lw = 1.85 if is_limma_sig else 0.55

                ax.scatter(
                    [x_idx],
                    [y],
                    s=size,
                    color=[rgba],
                    edgecolors=edge_col,
                    linewidths=edge_lw,
                    zorder=3,
                )

                if math.isfinite(f_p) and f_p < 0.05:
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    star_color = "#ffffff" if lum < 0.55 else "#111111"
                    ax.text(
                        x_idx,
                        y - 0.03,
                        "*",
                        ha="center",
                        va="center",
                        fontsize=10.5,
                        fontweight="bold",
                        color=star_color,
                        zorder=4,
                    )

        ax.set_xlim(-0.6, len(DOTPLOT_COLS) - 0.4)
        ax.set_ylim(y_bot, y_top)
        ax.set_xticks(range(len(DOTPLOT_COLS)))
        ax.set_xticklabels([lbl for _, _, lbl in DOTPLOT_COLS], fontsize=8.8)
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=5)
        ax.set_title(eng_label, fontsize=11.5, fontweight="bold", pad=26)
        for sp in ("right", "bottom", "left"):
            ax.spines[sp].set_color("#cbd5e1")
        ax.spines["top"].set_visible(False)

    ax_mq.set_yticks([y for y, _ in y_rows])
    ax_mq.set_yticklabels([t["Gene"] for _, t in y_rows], fontsize=8.2, fontweight="bold")
    ax_mq.tick_params(axis="y", length=0, pad=6)
    ax_fp.set_yticks([])

    # Draw IP3 negative-control status tiles
    for y, t in y_rows:
        for col_i, bg_key in enumerate(("BG_MQ", "BG_FP")):
            status = t[bg_key]
            tile_color = BG_COLORS.get(status, "#F0F0F0")
            rect = Rectangle(
                (col_i - 0.42, y - 0.36),
                0.84,
                0.72,
                facecolor=tile_color,
                edgecolor="#ffffff",
                linewidth=0.8,
                zorder=3,
            )
            ax_bg.add_patch(rect)

    ax_bg.set_xlim(-0.55, 1.55)
    ax_bg.set_ylim(y_bot, y_top)
    ax_bg.set_xticks([0, 1])
    ax_bg.set_xticklabels(["MQ", "FP"], fontsize=8.8, fontweight="bold")
    ax_bg.xaxis.tick_top()
    ax_bg.tick_params(axis="x", length=0, pad=5)
    ax_bg.set_yticks([])
    ax_bg.set_title("IP3 control\nstatus", fontsize=10.5, fontweight="bold", pad=20)
    for sp in ("right", "bottom", "left"):
        ax_bg.spines[sp].set_color("#cbd5e1")
    ax_bg.spines["top"].set_visible(False)

    # Bottom legends inside dedicated axes
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.115, 0.105, 0.22, 0.014])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-3, -2, -1, 0, 1, 2, 3])
    cb.ax.tick_params(labelsize=7.8)
    cb.set_label(r"Mean $\log_2\mathrm{FC}$ (GALD vs. control)", fontsize=8.2, labelpad=3)

    bg_handles = [
        Patch(facecolor=BG_COLORS[lbl], edgecolor="#9ca3af", lw=0.6, label=lbl)
        for lbl in BG_LEGEND_ORDER
    ]
    fig.legend(
        handles=[
            Patch(facecolor=untested_color, edgecolor="#6b7280", label=r"Not tested by limma ($n<2$/group)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#9ca3af", markeredgecolor="#6b7280", markersize=math.sqrt(26 + 205 * 2 / 14), label="2/14 GALD"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#9ca3af", markeredgecolor="#6b7280", markersize=math.sqrt(26 + 205 * 7 / 14), label="7/14 GALD"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#9ca3af", markeredgecolor="#6b7280", markersize=math.sqrt(26 + 205 * 1.0), label="14/14 GALD"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#d6604d", markeredgecolor="#111111", markeredgewidth=1.8, markersize=9.5, label=r"limma: $\log_2\mathrm{FC}\geq 1.0$, $p_{\mathrm{adj}}<0.05$"),
            Line2D([0], [0], marker="$*$", color="w", markerfacecolor="#111111", markeredgecolor="#111111", markersize=8.5, label=r"Fisher: one-sided $p<0.05$"),
        ],
        loc="center left",
        bbox_to_anchor=(0.365, 0.112),
        ncol=3,
        frameon=False,
        fontsize=7.9,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    fig.legend(
        handles=bg_handles,
        title="IP3 paired negative-control status (MQ: with MBR; FP: dedicated no-MBR search)",
        title_fontsize=8.2,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.015),
        ncol=4,
        frameon=False,
        fontsize=7.8,
        columnspacing=1.25,
        handletextpad=0.45,
    )

    pdf_path = out_dir / "All37_Significant_Hits_Summary_DotPlot.pdf"
    png_path = out_dir / "All37_Significant_Hits_Summary_DotPlot.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved Summary Dot-Plot PDF: {pdf_path.resolve()}")
    print(f"Saved Summary Dot-Plot PNG: {png_path.resolve()}")


# ==========================================
# MAIN
# ==========================================
def main():
    parser = argparse.ArgumentParser(
        description="Generate compact publication-ready scatter+boxplots and a 37-protein summary dot-plot."
    )
    parser.add_argument(
        "--set",
        dest="set_choice",
        choices=["all", "cross", "single", "skp1", "dotplot"],
        default="all",
        help="Which figure set(s) to generate (default: all).",
    )
    parser.add_argument("--genes", nargs="+", default=None, help="Optional custom gene list to render as a compact grid.")
    parser.add_argument(
        "--include-skp1",
        action="store_true",
        help="Append SKP1 as a 7th row (separated by a dashed divider) on the cross-engine figure.",
    )
    parser.add_argument("--no-lb", action="store_true", help="Omit IP3 matched negative control boxes.")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--rscript", default=RSCRIPT_BIN)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cross_targets, single_targets = load_all_targets(out_dir)

    if args.genes:
        seen = set()
        custom_targets = []
        lookup_all = {t["Gene"]: t for t in (cross_targets + single_targets)}
        for g in args.genes:
            gs = g.strip()
            if gs and gs not in seen:
                seen.add(gs)
                custom_targets.append(
                    lookup_all.get(gs, {
                        "Gene": gs,
                        "Category": "Custom target",
                        "Standout_Engine": "Custom",
                        "BG_MQ": "Not detected in IP3",
                        "BG_FP": "Not detected in IP3",
                    })
                )
        stat_targets = custom_targets
    else:
        stat_targets = cross_targets + single_targets

    print("Loading cached MaxQuant and FragPipe (IM-MS) datasets...")
    mq_all = get_maxquant_datasets(cache_dir)
    fp_all = get_fragpipe_imms_datasets(cache_dir)
    exp_data = prepare_all_experiments(mq_all, fp_all)

    print("\nComputing conventional statistics (observed-only limma log2FC / p_adj + Fisher's exact test)...")
    stats_lookup = {}
    for eng_key, _ in ENGINE_SPECS:
        for exp_key, _, _ in EXP_SPECS:
            payload = exp_data[(eng_key, exp_key)]
            for comp_name, g_case, g_ctrl in COMPARISONS_BY_EXP[exp_key]:
                c_samps = payload["liver_cohorts"].get(g_case, [])
                k_samps = payload["liver_cohorts"].get(g_ctrl, [])
                stats_lookup[(eng_key, exp_key, comp_name)] = compute_conventional_stats(
                    payload["liver_wide_raw"],
                    c_samps,
                    k_samps,
                    rscript_bin=args.rscript,
                    label=f"{eng_key}_{comp_name}",
                )

    collect_target_stats_tsv(stat_targets, stats_lookup, out_dir / "Candidate_Hits_Conventional_Stats.tsv")

    if args.genes:
        save_engine_boxplot_outputs(
            targets=custom_targets,
            stats_lookup=stats_lookup,
            exp_data=exp_data,
            out_dir=out_dir,
            file_prefix="Custom_Hits_Boxplots",
            title_prefix="Selected proteins across IP1–IP3",
            include_lb=(not args.no_lb),
            max_per_page=6,
            save_png_single_page=True,
        )
        print(f"\nDone. All outputs written to: {out_dir.resolve()}")
        return

    if args.set_choice in ("all", "cross"):
        cross_plot_list = list(cross_targets)
        divider_gene = None
        if args.include_skp1 and not any(t["Gene"] == "SKP1" for t in cross_plot_list):
            skp1_entry = next((t for t in single_targets if t["Gene"] == "SKP1"), None)
            if skp1_entry is not None:
                cross_plot_list.append(skp1_entry)
                divider_gene = "SKP1"
        save_engine_boxplot_outputs(
            targets=cross_plot_list,
            stats_lookup=stats_lookup,
            exp_data=exp_data,
            out_dir=out_dir,
            file_prefix="CrossEngine_Hits_Boxplots",
            title_prefix="Cross-engine reproducible proteins across IP1–IP3",
            include_lb=(not args.no_lb),
            max_per_page=7 if divider_gene else 6,
            save_png_single_page=True,
            divider_before_gene=divider_gene,
        )

    if args.set_choice in ("all", "single"):
        save_engine_boxplot_outputs(
            targets=single_targets,
            stats_lookup=stats_lookup,
            exp_data=exp_data,
            out_dir=out_dir,
            file_prefix="SingleEngine_Standouts_Boxplots",
            title_prefix="Single-engine standout proteins across IP1–IP3",
            include_lb=(not args.no_lb),
            max_per_page=6,
            save_png_single_page=False,
            group_by_standout_engine=True,
        )

    if args.set_choice in ("all", "skp1"):
        skp1_entry = next(
            (t for t in (single_targets + cross_targets) if t["Gene"] == "SKP1"),
            {
                "Gene": "SKP1",
                "Category": "Single-engine standout",
                "Standout_Engine": "MaxQuant Only",
                "BG_MQ": "Not detected in IP3",
                "BG_FP": "Not detected in IP3",
            },
        )
        save_engine_boxplot_outputs(
            targets=[skp1_entry],
            stats_lookup=stats_lookup,
            exp_data=exp_data,
            out_dir=out_dir,
            file_prefix="SKP1_Boxplots",
            title_prefix="SKP1 across IP1–IP3",
            include_lb=(not args.no_lb),
            max_per_page=1,
            save_png_single_page=True,
            single_page_subtitle="",
        )

    if args.set_choice in ("all", "dotplot"):
        render_summary_dotplot(cross_targets, single_targets, stats_lookup, out_dir)

    print(f"\nDone. All outputs written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
