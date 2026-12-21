#!/usr/bin/env python3
"""
Per-Experiment Scatter + Boxplot Visualizations for Cross-Engine and Single-Engine Hits.

Generates two statistically distinct sets of multi-panel PDFs (one protein per page,
keeping IP1, IP2, and IP3 strictly separated on independent y-axes because LFQ intensities
are not comparable across runs) with explicit sample-presence badges (e.g., 3/14)
shown inside each boxplot column:

  1. Conventional Statistics:
     - Observed-only log2(LFQ Intensity) (LFQ > 0; zeroes/NaNs treated as missing).
     - Empirical Bayes limma (BH-FDR) + one-sided Fisher's exact test (GALD > Control).
     - Optional IP3 subject-matched Lysis Buffer (LB) negative control overlay.

  2. Compositional Data Analysis (CoDA / CLR):
     - Per-experiment simplex closure + Martín-Fernández et al. (2003) multiplicative
       zero replacement + log2 Centered Log-Ratio (CLR) transformation (run strictly
       within each experiment's liver-lysate proteome simplex; IP3 LB controls omitted
       because blank buffer proteomes lie on a fundamentally different simplex).
     - Full-simplex Mann-Whitney U (BH-FDR, ALDEx2-style primary test), full-simplex
       CLR limma (BH-FDR), and observed-only CLR limma (BH-FDR sensitivity check).
     - Solid markers = detected (LFQ > 0); hollow circles = below-LOD zero-replaced.

Usage (from scripts/HPC_scripts/ or HPC data_analysis/ directory):
    python plot_significant_hits_boxplots.py
    python plot_significant_hits_boxplots.py --mode conventional --set cross
    python plot_significant_hits_boxplots.py --mode coda --genes SKP1 CAT TAGLN2
    python plot_significant_hits_boxplots.py --no-lb
"""

import argparse
import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Force headless backend on HPC

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import fisher_exact, mannwhitneyu, ttest_ind

from helper_functions.master_analytical_modules import _LIMMA_R_SCRIPT, run_limma_r
from helper_functions.master_data_handlers import (
    _select_representative_protein_groups,
    get_fragpipe_imms_datasets,
    get_maxquant_datasets,
    resolve_feature_gene_ids,
)

# ==========================================
# CONFIGURATION & DEFAULTS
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
    "Healthy donor": "Normal\nmothers",
    "GALD_spouse": "GALD\nspouses",
    "GALD (LB)": "GALD\n(LB)",
    "Non-GALD (LB)": "Non-GALD\n(LB)",
}

COHORT_LEGEND_LABELS = {
    "GALD": "GALD mothers",
    "Healthy donor": "Normal mothers",
    "GALD_spouse": "GALD spouses",
    "GALD (LB)": "GALD neg. control (LB)",
    "Non-GALD (LB)": "Non-GALD neg. control (LB)",
}

ENGINE_SPECS = [
    ("MaxQuant", "MaxQuant"),
    ("FragPipe_IMMS", "FragPipe (IM-MS)"),
]

EXP_SPECS = [
    ("IP1", "IP1 (Run 4)", ["GALD", "Healthy donor"]),
    ("IP2", "IP2 (Run 5)", ["GALD", "GALD_spouse"]),
    ("IP3", "IP3 (Run 6)", ["GALD", "Healthy donor", "GALD_spouse"]),
]

COMPARISONS_BY_EXP = {
    "IP1": [("IP1", "GALD", "Healthy donor")],
    "IP2": [("IP2", "GALD", "GALD_spouse")],
    "IP3": [
        ("IP3_mother", "GALD", "Healthy donor"),
        ("IP3_spouse", "GALD", "GALD_spouse"),
    ],
}


# ==========================================
# TARGET LOADING
# ==========================================
def _read_master_targets(tsv_path: Path, category_label: str, fallback_genes: list[str]) -> list[dict]:
    """Load target protein list and metadata from a MASTER_*.tsv table with clean fallback."""
    if tsv_path.exists():
        df = pd.read_csv(tsv_path, sep="\t")
        if "Gene" in df.columns and not df.empty:
            targets = []
            for _, row in df.iterrows():
                gene = str(row["Gene"]).strip()
                if not gene or gene.lower() in {"nan", "none", "na"}:
                    continue
                sig_subs = str(row.get("Significant_Subsets(MQ|FP)", row.get("Independent_Runs(MQ|FP)", "-"))).strip()
                targets.append({
                    "Gene": gene,
                    "Category": category_label,
                    "Standout_Engine": str(row.get("Standout_Engine", "Both Engines")).strip(),
                    "Sig_Subsets": sig_subs,
                    "BG_MQ": str(row.get("Background_Status(MQ)", "Not Evaluated")).strip(),
                    "BG_FP": str(row.get("Background_Status(FP)", "Not Evaluated")).strip(),
                })
            print(f"Loaded {len(targets)} targets from {tsv_path.name}")
            return targets

    print(f"Warning: {tsv_path} not found; using built-in V5 fallback list ({len(fallback_genes)} genes).")
    return [
        {
            "Gene": g,
            "Category": category_label,
            "Standout_Engine": "Unknown",
            "Sig_Subsets": "-",
            "BG_MQ": "Not Evaluated",
            "BG_FP": "Not Evaluated",
        }
        for g in fallback_genes
    ]


def load_target_sets(out_dir: Path, set_choice: str, custom_genes: list[str] | None) -> list[tuple[str, str, list[dict]]]:
    """Return list of (suffix, label, targets_list) groups to render."""
    if custom_genes:
        seen = set()
        cleaned = []
        for g in custom_genes:
            gs = g.strip()
            if gs and gs not in seen:
                seen.add(gs)
                cleaned.append({
                    "Gene": gs,
                    "Category": "Custom Target",
                    "Standout_Engine": "Custom",
                    "Sig_Subsets": "-",
                    "BG_MQ": "See summary table",
                    "BG_FP": "See summary table",
                })
        return [("Custom", "Custom Target List", cleaned)]

    groups = []
    if set_choice in ("all", "cross"):
        cross = _read_master_targets(
            out_dir / "MASTER_CrossEngine_Relevant_Proteins.tsv",
            "Cross-Engine Reproducible Hit",
            DEFAULT_CROSS_ENGINE_GENES,
        )
        groups.append(("CrossEngine", "Cross-Engine Reproducible Hits", cross))
    if set_choice in ("all", "single"):
        single = _read_master_targets(
            out_dir / "MASTER_SingleEngine_Standouts.tsv",
            "Single-Engine Standout",
            DEFAULT_SINGLE_ENGINE_GENES,
        )
        groups.append(("SingleEngine", "Single-Engine Standouts", single))
    return groups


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

    # Record complete cohort denominators BEFORE pivoting/filtering proteins
    uniq_meta = df[["Sample", "Cohort_Key"]].drop_duplicates("Sample")
    cohort_samples: dict[str, list[str]] = {}
    for c_key, grp in uniq_meta.groupby("Cohort_Key"):
        cohort_samples[str(c_key)] = sorted(grp["Sample"].tolist())

    df_clean = resolve_feature_gene_ids(df, inplace=False)
    df_clean = df_clean.dropna(subset=["Gene"]).copy()
    df_clean[quant_col] = pd.to_numeric(df_clean[quant_col], errors="coerce")

    wide_raw = _select_representative_protein_groups(df_clean, quant_col, sample_col="Sample")

    # Ensure every known sample exists as a column (even if it had 0 resolved genes)
    all_samples = sorted(uniq_meta["Sample"].tolist())
    if not wide_raw.empty:
        wide_raw = wide_raw.reindex(columns=all_samples)
        wide_raw = wide_raw.where(wide_raw > 0)
    else:
        wide_raw = pd.DataFrame(columns=all_samples)

    return wide_raw, cohort_samples


# ==========================================
# STATISTICS & COMPOSITIONAL DATA ANALYSIS
# ==========================================
def bh_adjust(pvals) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment preserving NaNs and enforcing monotonicity."""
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


def multiplicative_zero_replacement_and_clr(
    wide_raw: pd.DataFrame,
    delta_factor: float = 0.65,
    max_replaced_mass: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Close each sample to the D-part proteome simplex, apply Martín-Fernández et al. (2003)
    multiplicative zero replacement (preserving exact ratios among all detected proteins),
    and compute the log2 Centered Log-Ratio (CLR) transformation.

    Parameters
    ----------
    wide_raw : pd.DataFrame
        Proteins (rows) x Samples (columns) matrix of strictly positive LFQ intensities
        with NaN for missing/zero values, for ONE experiment and ONE sample matrix.
    delta_factor : float
        Multiplier applied to each sample's minimum observed proportion (default 0.65).
    max_replaced_mass : float
        Upper cap on the total probability mass reassigned to zeros in a sparse sample
        (default 0.25), guaranteeing non-zero multiplicative scaling of observed parts.

    Returns
    -------
    clr_df : pd.DataFrame
        log2 CLR matrix (columns sum to 0 within floating-point precision).
    detected_mask_df : pd.DataFrame
        Boolean DataFrame aligned to clr_df marking genuinely detected (LFQ > 0) entries.
    """
    if wide_raw is None or wide_raw.empty:
        return pd.DataFrame(), pd.DataFrame()

    raw_pos = wide_raw.where(wide_raw > 0)
    keep_rows = raw_pos.notna().any(axis=1)
    sub = raw_pos.loc[keep_rows].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    det_mask = sub.notna()
    vals = sub.fillna(0.0).to_numpy(dtype=float)
    n_parts, n_samps = vals.shape
    clr_mat = np.full((n_parts, n_samps), np.nan, dtype=float)

    for j in range(n_samps):
        col = vals[:, j]
        col_sum = float(col.sum())
        if not np.isfinite(col_sum) or col_sum <= 0.0:
            continue

        props = col / col_sum
        zero_mask = props <= 0.0
        n_zero = int(zero_mask.sum())

        if 0 < n_zero < n_parts:
            p_min = float(props[~zero_mask].min())
            delta = min(delta_factor * p_min, max_replaced_mass / n_zero)
            if delta <= 0.0:
                delta = 1e-12
            replaced = np.empty(n_parts, dtype=float)
            replaced[zero_mask] = delta
            replaced[~zero_mask] = props[~zero_mask] * (1.0 - n_zero * delta)
        elif n_zero == 0:
            replaced = props
        else:
            continue

        log2_p = np.log2(replaced)
        clr_mat[:, j] = log2_p - float(log2_p.mean())

    clr_df = pd.DataFrame(clr_mat, index=sub.index, columns=sub.columns)
    return clr_df, det_mask


def run_limma_on_log_matrix(
    log_df: pd.DataFrame,
    c_samps: list[str],
    k_samps: list[str],
    min_obs_per_group: int = MIN_OBS_PER_GROUP,
    rscript_bin: str = RSCRIPT_BIN,
    label: str = "limma",
) -> pd.DataFrame:
    """
    Run Bioconductor limma (lmFit + eBayes) directly on an ALREADY log2-transformed matrix
    (e.g., CLR values containing negative numbers) without re-logging or masking <= 0.
    Falls back to Welch's t-test + BH-FDR if Rscript is unavailable or fails.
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
            print(f"    Warning: R limma failed for {label} ({exc}); falling back to Welch t-test + BH-FDR.")
    else:
        print(f"    Warning: '{rscript_bin}' not found for {label}; falling back to Welch t-test + BH-FDR.")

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


def _compute_robust_coda_effect(g_vals: np.ndarray, k_vals: np.ndarray) -> float:
    """ALDEx2-inspired effect size: difference in medians divided by max(MAD_G, MAD_K)."""
    g_vals = g_vals[np.isfinite(g_vals)]
    k_vals = k_vals[np.isfinite(k_vals)]
    if len(g_vals) == 0 or len(k_vals) == 0:
        return np.nan
    med_g = float(np.median(g_vals))
    med_k = float(np.median(k_vals))
    diff = med_g - med_k
    mad_g = 1.4826 * float(np.median(np.abs(g_vals - med_g)))
    mad_k = 1.4826 * float(np.median(np.abs(k_vals - med_k)))
    scale = max(mad_g, mad_k)
    if scale <= 1e-12:
        sd_g = float(np.std(g_vals, ddof=1)) if len(g_vals) > 1 else 0.0
        sd_k = float(np.std(k_vals, ddof=1)) if len(k_vals) > 1 else 0.0
        scale = max(sd_g, sd_k)
    if scale <= 1e-12:
        return np.nan
    return diff / scale


def compute_conventional_stats(
    wide_raw: pd.DataFrame,
    c_samps: list[str],
    k_samps: list[str],
    rscript_bin: str = RSCRIPT_BIN,
    label: str = "conv",
) -> pd.DataFrame:
    """Compute observed-only limma (BH-FDR), Fisher's exact test, Welch t-test, and MWU."""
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
            l_fdr = float(lr["FDR"])
            l_meth = str(lr.get("Method", "limma"))
        else:
            l_fc, l_p, l_fdr, l_meth = np.nan, np.nan, np.nan, "not_tested"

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
            "Limma_FDR": l_fdr,
            "Fisher_OneSided_p": fish_p,
            "Welch_Obs_p": welch_p,
            "MWU_Obs_p": mwu_p,
        })

    return pd.DataFrame(rows).set_index("Gene")


def compute_coda_stats(
    clr_df: pd.DataFrame,
    det_mask_df: pd.DataFrame,
    c_samps: list[str],
    k_samps: list[str],
    rscript_bin: str = RSCRIPT_BIN,
    label: str = "coda",
) -> pd.DataFrame:
    """
    Compute Compositional Data Analysis (CoDA) statistics on the experiment's CLR matrix:
      1. Primary ALDEx2-style test: two-sided Mann-Whitney U + BH-FDR across ALL D proteins.
      2. Full-simplex CLR limma + BH-FDR across ALL D proteins.
      3. Observed-only CLR limma + BH-FDR (sensitivity check masking zero-replaced entries).
    """
    if clr_df is None or clr_df.empty:
        return pd.DataFrame()

    # 1. Full-simplex CLR limma
    limma_full = run_limma_on_log_matrix(
        clr_df, c_samps, k_samps,
        min_obs_per_group=MIN_OBS_PER_GROUP,
        rscript_bin=rscript_bin,
        label=f"{label}_fullCLR",
    )

    # 2. Observed-only CLR limma (mask AFTER CLR transform so denominators remain intact!)
    clr_obs = clr_df.where(det_mask_df)
    limma_obs = run_limma_on_log_matrix(
        clr_obs, c_samps, k_samps,
        min_obs_per_group=MIN_OBS_PER_GROUP,
        rscript_bin=rscript_bin,
        label=f"{label}_obsCLR",
    )

    n_c, n_k = len(c_samps), len(k_samps)
    c_clr = clr_df[c_samps].to_numpy(dtype=float)
    k_clr = clr_df[k_samps].to_numpy(dtype=float)
    c_det_arr = det_mask_df[c_samps].to_numpy(dtype=bool)
    k_det_arr = det_mask_df[k_samps].to_numpy(dtype=bool)

    mwu_p_all = np.full(len(clr_df), np.nan, dtype=float)
    rows = []
    for i, gene in enumerate(clr_df.index):
        cv = c_clr[i][np.isfinite(c_clr[i])]
        kv = k_clr[i][np.isfinite(k_clr[i])]
        c_det = int(c_det_arr[i].sum())
        k_det = int(k_det_arr[i].sum())
        fish_p = _safe_fisher_greater(c_det, n_c, k_det, n_k)

        if len(cv) >= 2 and len(kv) >= 2:
            if np.all(cv == cv[0]) and np.all(kv == kv[0]) and cv[0] == kv[0]:
                mwu_p = 1.0
            else:
                _, mwu_p = mannwhitneyu(cv, kv, alternative="two-sided", method="auto")
                mwu_p = float(mwu_p)
        else:
            mwu_p = np.nan
        mwu_p_all[i] = mwu_p

        med_g = float(np.median(cv)) if len(cv) > 0 else np.nan
        med_k = float(np.median(kv)) if len(kv) > 0 else np.nan
        mean_g = float(np.mean(cv)) if len(cv) > 0 else np.nan
        mean_k = float(np.mean(kv)) if len(kv) > 0 else np.nan
        d_clr_med = (med_g - med_k) if (np.isfinite(med_g) and np.isfinite(med_k)) else np.nan
        d_clr_mean = (mean_g - mean_k) if (np.isfinite(mean_g) and np.isfinite(mean_k)) else np.nan
        effect_sz = _compute_robust_coda_effect(cv, kv)

        if not limma_full.empty and gene in limma_full.index:
            lf = limma_full.loc[gene]
            f_dclr, f_p, f_fdr = float(lf["Log2FC"]), float(lf["p_value"]), float(lf["FDR"])
        else:
            f_dclr, f_p, f_fdr = np.nan, np.nan, np.nan

        if not limma_obs.empty and gene in limma_obs.index:
            lo = limma_obs.loc[gene]
            o_dclr, o_p, o_fdr = float(lo["Log2FC"]), float(lo["p_value"]), float(lo["FDR"])
        else:
            o_dclr, o_p, o_fdr = np.nan, np.nan, np.nan

        rows.append({
            "Gene": gene,
            "Simplex_Parts_D": len(clr_df),
            "GALD_Det": c_det,
            "GALD_n": n_c,
            "Ctrl_Det": k_det,
            "Ctrl_n": n_k,
            "GALD_Median_CLR": med_g,
            "Ctrl_Median_CLR": med_k,
            "GALD_Mean_CLR": mean_g,
            "Ctrl_Mean_CLR": mean_k,
            "Delta_CLR_Median": d_clr_med,
            "Delta_CLR_Mean": d_clr_mean,
            "CoDA_Effect_Size": effect_sz,
            "CoDA_MWU_Full_p": mwu_p,
            "CoDA_Limma_Full_DeltaCLR": f_dclr,
            "CoDA_Limma_Full_p": f_p,
            "CoDA_Limma_Full_FDR": f_fdr,
            "CoDA_Limma_Obs_DeltaCLR": o_dclr,
            "CoDA_Limma_Obs_p": o_p,
            "CoDA_Limma_Obs_FDR": o_fdr,
            "Fisher_OneSided_p": fish_p,
        })

    out_df = pd.DataFrame(rows)
    out_df["CoDA_MWU_Full_FDR"] = bh_adjust(mwu_p_all)
    return out_df.set_index("Gene")


# ==========================================
# PLOTTING HELPERS
# ==========================================
def _fmt_p(val: float) -> str:
    if val is None or not np.isfinite(val):
        return "NA"
    if val < 1e-4:
        return f"{val:.1e}"
    if val < 0.001:
        return f"{val:.4f}"
    return f"{val:.3f}"


def _deterministic_jitter(key: str, n: int, width: float = 0.16) -> np.ndarray:
    digest = hashlib.md5(key.encode("utf-8")).digest()
    seed = GLOBAL_SEED + int.from_bytes(digest[:4], "little") % 1_000_000
    rng = np.random.default_rng(seed)
    return rng.uniform(-width, width, size=n)


def _draw_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, highlight: bool = False):
    color = "#922B21" if highlight else "#555555"
    lw = 1.25 if highlight else 0.9
    weight = "bold" if highlight else "normal"
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, lw=lw, clip_on=False)
    ax.text(
        0.5 * (x1 + x2),
        y + h * 1.18,
        text,
        ha="center",
        va="bottom",
        fontsize=6.6,
        color=color,
        fontweight=weight,
    )


def _build_legend_handles(mode: str, include_lb: bool):
    cohorts = ["GALD", "Healthy donor", "GALD_spouse"]
    if mode == "conventional" and include_lb:
        cohorts += ["GALD (LB)", "Non-GALD (LB)"]

    handles = [
        Patch(facecolor=COHORT_COLORS[c], edgecolor=COHORT_COLORS[c], alpha=0.35, label=COHORT_LEGEND_LABELS[c])
        for c in cohorts
    ]
    if mode == "coda":
        handles.append(
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#333333", markersize=6.5, label="Detected (LFQ > 0)")
        )
        handles.append(
            Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#333333", markeredgewidth=1.1, markersize=6.0, label="Below-LOD (mult. zero-replaced)")
        )
    return handles


def _plot_protein_page(
    pdf: PdfPages,
    target_info: dict,
    mode: str,
    exp_data: dict,
    stats_lookup: dict,
    include_lb: bool,
):
    """Render one landscape page (2 engines x 3 separate experiments) for a single protein."""
    gene = target_info["Gene"]
    use_lb_panel = (mode == "conventional") and include_lb
    width_ratios = [1.0, 1.0, 1.55] if use_lb_panel else [1.0, 1.0, 1.25]

    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(16.5, 9.2),
        sharey=False,
        gridspec_kw={"width_ratios": width_ratios, "wspace": 0.24, "hspace": 0.40},
    )

    mode_title = "Conventional: Observed-Only log2(LFQ)" if mode == "conventional" else "Compositional: log2(CLR), Mult. Zero Replacement"
    fig.suptitle(
        f"{gene}  —  {target_info['Category']}   [{mode_title}]",
        fontsize=14,
        fontweight="bold",
        y=0.968,
    )
    fig.text(
        0.5,
        0.927,
        f"Sig. Subsets (MQ|FP): {target_info['Sig_Subsets']}   |   "
        f"IP3 BG (MQ): {target_info['BG_MQ']}   |   "
        f"IP3 BG (FP no-MBR): {target_info['BG_FP']}",
        ha="center",
        va="center",
        fontsize=8.7,
        color="#333333",
    )

    handles = _build_legend_handles(mode, include_lb=use_lb_panel)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=len(handles),
        frameon=False,
        fontsize=8.3,
    )

    for row_idx, (eng_key, eng_label) in enumerate(ENGINE_SPECS):
        for col_idx, (exp_key, exp_label, liver_cohorts) in enumerate(EXP_SPECS):
            ax = axes[row_idx, col_idx]
            payload = exp_data.get((eng_key, exp_key))
            if payload is None:
                ax.text(0.5, 0.5, "Dataset unavailable", ha="center", va="center", transform=ax.transAxes, color="#777777")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{eng_label} — {exp_label}", fontsize=10, fontweight="bold")
                continue

            cohorts = list(liver_cohorts)
            if exp_key == "IP3" and use_lb_panel and payload.get("lb_cohorts"):
                cohorts += ["GALD (LB)", "Non-GALD (LB)"]

            positions = np.arange(len(cohorts), dtype=float)
            all_vals = []
            cohort_plot_info = []

            for pos, c_key in zip(positions, cohorts):
                is_lb = c_key.endswith("(LB)")
                if is_lb:
                    s_list = payload["lb_cohorts"].get(c_key, [])
                    w_raw = payload["lb_wide_raw"]
                    n_total = len(s_list)
                    if not w_raw.empty and gene in w_raw.index and s_list:
                        raw_s = w_raw.loc[gene, s_list]
                        obs_vals = np.log2(raw_s[raw_s.notna() & (raw_s > 0)].to_numpy(dtype=float))
                    else:
                        obs_vals = np.array([], dtype=float)
                    cohort_plot_info.append({
                        "pos": pos, "c_key": c_key, "is_lb": True,
                        "plot_vals": obs_vals, "det_flags": np.ones(len(obs_vals), dtype=bool),
                        "k_det": len(obs_vals), "n_total": n_total,
                    })
                    if len(obs_vals) > 0:
                        all_vals.extend(obs_vals.tolist())
                else:
                    s_list = payload["liver_cohorts"].get(c_key, [])
                    n_total = len(s_list)
                    if mode == "conventional":
                        w_raw = payload["liver_wide_raw"]
                        if not w_raw.empty and gene in w_raw.index and s_list:
                            raw_s = w_raw.loc[gene, s_list]
                            obs_vals = np.log2(raw_s[raw_s.notna() & (raw_s > 0)].to_numpy(dtype=float))
                        else:
                            obs_vals = np.array([], dtype=float)
                        cohort_plot_info.append({
                            "pos": pos, "c_key": c_key, "is_lb": False,
                            "plot_vals": obs_vals, "det_flags": np.ones(len(obs_vals), dtype=bool),
                            "k_det": len(obs_vals), "n_total": n_total,
                        })
                        if len(obs_vals) > 0:
                            all_vals.extend(obs_vals.tolist())
                    else:
                        clr_df = payload["clr_df"]
                        det_df = payload["det_mask_df"]
                        if not clr_df.empty and gene in clr_df.index and s_list:
                            c_vals = clr_df.loc[gene, s_list].to_numpy(dtype=float)
                            d_flags = det_df.loc[gene, s_list].to_numpy(dtype=bool)
                            valid = np.isfinite(c_vals)
                            c_vals = c_vals[valid]
                            d_flags = d_flags[valid]
                        else:
                            c_vals = np.array([], dtype=float)
                            d_flags = np.array([], dtype=bool)
                        cohort_plot_info.append({
                            "pos": pos, "c_key": c_key, "is_lb": False,
                            "plot_vals": c_vals, "det_flags": d_flags,
                            "k_det": int(d_flags.sum()), "n_total": n_total,
                        })
                        if len(c_vals) > 0:
                            all_vals.extend(c_vals.tolist())

            # Subtle shading for IP3 LB negative-control region (Conventional mode)
            if exp_key == "IP3" and use_lb_panel and len(cohorts) == 5:
                ax.axvspan(2.5, 4.65, color="#f2f2f2", zorder=0)
                ax.axvline(2.5, color="#999999", ls="--", lw=0.9, zorder=1)

            if mode == "coda":
                ax.axhline(0.0, color="#666666", ls=":", lw=0.9, zorder=1)

            # Determine y-limits with headroom for brackets and bottom room for presence badges
            has_data = len(all_vals) > 0
            if has_data:
                y_min = float(np.min(all_vals))
                y_max = float(np.max(all_vals))
                span = max(y_max - y_min, 1.5 if mode == "conventional" else 1.2)
            else:
                y_min, y_max, span = (10.0, 20.0, 10.0) if mode == "conventional" else (-2.0, 2.0, 4.0)

            n_brackets = len(COMPARISONS_BY_EXP[exp_key])
            top_pad = (0.34 if n_brackets == 2 else 0.24) * span
            bot_pad = 0.22 * span
            y_lo = y_min - bot_pad
            y_hi = y_max + top_pad
            ax.set_ylim(y_lo, y_hi)
            ax.set_xlim(-0.55, len(cohorts) - 0.35)

            # Draw boxes, scatter dots, and presence badges
            badge_y = y_min - 0.11 * span
            for info in cohort_plot_info:
                pos = info["pos"]
                c_key = info["c_key"]
                vals = info["plot_vals"]
                d_flags = info["det_flags"]
                color = COHORT_COLORS[c_key]

                if len(vals) >= 2:
                    bp = ax.boxplot(
                        [vals],
                        positions=[pos],
                        widths=0.52,
                        patch_artist=True,
                        showfliers=False,
                        zorder=2,
                        medianprops=dict(color="#111111", linewidth=1.4),
                        whiskerprops=dict(color=color, linewidth=1.0),
                        capprops=dict(color=color, linewidth=1.0),
                        boxprops=dict(facecolor=color, edgecolor=color, alpha=0.26, linewidth=1.1),
                    )
                    _ = bp
                elif len(vals) == 1:
                    ax.plot([pos - 0.18, pos + 0.18], [vals[0], vals[0]], color="#111111", lw=1.6, zorder=2)

                if len(vals) > 0:
                    jit = _deterministic_jitter(f"{gene}|{eng_key}|{exp_key}|{c_key}|{mode}", len(vals))
                    det_vals = vals[d_flags]
                    det_jit = jit[d_flags]
                    if len(det_vals) > 0:
                        ax.scatter(
                            pos + det_jit,
                            det_vals,
                            s=30,
                            color=color,
                            edgecolors="white",
                            linewidths=0.55,
                            alpha=0.90,
                            zorder=4,
                        )
                    nd_vals = vals[~d_flags]
                    nd_jit = jit[~d_flags]
                    if len(nd_vals) > 0:
                        ax.scatter(
                            pos + nd_jit,
                            nd_vals,
                            s=25,
                            facecolors="none",
                            edgecolors=color,
                            linewidths=0.95,
                            alpha=0.65,
                            zorder=3,
                        )
                elif mode == "conventional":
                    ax.text(
                        pos,
                        0.5 * (y_min + y_max),
                        "ND",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="#888888",
                        fontstyle="italic",
                    )

                # Explicit presence badge inside each boxplot column
                badge_txt = f"{info['k_det']}/{info['n_total']}"
                ax.text(
                    pos,
                    badge_y,
                    badge_txt,
                    ha="center",
                    va="center",
                    fontsize=7.7,
                    fontweight="bold",
                    color="#1f2933",
                    bbox=dict(
                        boxstyle="round,pad=0.22",
                        facecolor=color,
                        edgecolor=color,
                        alpha=0.16,
                        lw=0.7,
                    ),
                    zorder=5,
                )

            if mode == "coda" and not has_data:
                ax.text(
                    0.5,
                    0.52,
                    "Not detected in experiment",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=8.5,
                    color="#777777",
                    fontstyle="italic",
                )

            if exp_key == "IP3" and use_lb_panel and len(cohorts) == 5:
                ax.text(
                    3.5,
                    y_hi - 0.04 * span,
                    "Neg. controls (LB)",
                    ha="center",
                    va="top",
                    fontsize=6.8,
                    color="#555555",
                    fontstyle="italic",
                )

            # Statistical brackets
            comps = COMPARISONS_BY_EXP[exp_key]
            for b_idx, (comp_name, g_case, g_ctrl) in enumerate(comps):
                x1 = float(cohorts.index(g_case))
                x2 = float(cohorts.index(g_ctrl))
                y_br = y_max + (0.045 + b_idx * 0.125) * span
                h_br = 0.030 * span
                st_df = stats_lookup.get((eng_key, exp_key, comp_name))
                if st_df is None or st_df.empty or gene not in st_df.index:
                    b_txt = "Not detected / n<2"
                    hl = False
                else:
                    sr = st_df.loc[gene]
                    if mode == "conventional":
                        l_fc = float(sr["Limma_Log2FC"]) if pd.notna(sr["Limma_Log2FC"]) else np.nan
                        l_fdr = float(sr["Limma_FDR"]) if pd.notna(sr["Limma_FDR"]) else np.nan
                        f_p = float(sr["Fisher_OneSided_p"]) if pd.notna(sr["Fisher_OneSided_p"]) else np.nan
                        if np.isfinite(l_fdr) and np.isfinite(l_fc):
                            l_part = f"limma Δ={l_fc:+.2f}, FDR={_fmt_p(l_fdr)}"
                        else:
                            l_part = "limma: n<2/grp"
                        b_txt = f"{l_part} | Fisher p={_fmt_p(f_p)}"
                        hl = bool(
                            (np.isfinite(l_fdr) and np.isfinite(l_fc) and l_fdr < 0.05 and l_fc >= 1.0)
                            or (np.isfinite(f_p) and f_p < 0.05)
                        )
                    else:
                        m_fdr = float(sr["CoDA_MWU_Full_FDR"]) if pd.notna(sr["CoDA_MWU_Full_FDR"]) else np.nan
                        d_clr = float(sr["Delta_CLR_Median"]) if pd.notna(sr["Delta_CLR_Median"]) else np.nan
                        o_fdr = float(sr["CoDA_Limma_Obs_FDR"]) if pd.notna(sr["CoDA_Limma_Obs_FDR"]) else np.nan
                        o_dclr = float(sr["CoDA_Limma_Obs_DeltaCLR"]) if pd.notna(sr["CoDA_Limma_Obs_DeltaCLR"]) else np.nan
                        m_part = f"MWU FDR={_fmt_p(m_fdr)} (ΔCLR={d_clr:+.2f})" if np.isfinite(m_fdr) else "MWU: NA"
                        o_part = f"Obs-CLR FDR={_fmt_p(o_fdr)}" if np.isfinite(o_fdr) else "Obs-CLR: n<2"
                        b_txt = f"{m_part} | {o_part}"
                        hl = bool(
                            (np.isfinite(m_fdr) and np.isfinite(d_clr) and m_fdr < 0.05 and d_clr > 0.0)
                            or (np.isfinite(o_fdr) and np.isfinite(o_dclr) and o_fdr < 0.05 and o_dclr > 0.0)
                        )
                _draw_bracket(ax, x1, x2, y_br, h_br, b_txt, highlight=hl)

            ax.set_xticks(positions)
            ax.set_xticklabels([COHORT_LABELS[c] for c in cohorts], fontsize=8.2)
            ax.tick_params(axis="y", labelsize=8.0)
            ax.grid(axis="y", alpha=0.25, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            sub_title = f"{eng_label} — {exp_label}"
            if mode == "coda" and payload.get("simplex_d", 0) > 0:
                sub_title += f"  (D={payload['simplex_d']})"
            ax.set_title(sub_title, fontsize=9.8, fontweight="bold", pad=8)

            if col_idx == 0:
                ax.set_ylabel(
                    "Observed log2(LFQ Intensity)" if mode == "conventional" else "log2(CLR)  [0 = sample geom. mean]",
                    fontsize=9.2,
                    fontweight="bold",
                )

    footer = (
        "Note: Experiments (IP1–IP3) and search engines are plotted on independent y-axes because LFQ intensities are not comparable across runs. "
        "Boxplots summarize observed (LFQ > 0) detections only; sample presence (k/n) is shown inside each column badge. "
        "Red bold bracket = significant enrichment (limma FDR<0.05 & log2FC>=1.0, or one-sided Fisher p<0.05)."
        if mode == "conventional"
        else
        "Note: Proper CoDA (Martín-Fernández et al. 2003 multiplicative zero replacement + log2 CLR) computed independently on each experiment's "
        "liver-lysate proteome simplex (D parts; IP3 LB controls omitted from simplex). Solid dots = detected (LFQ > 0); hollow circles = below-LOD "
        "zero-replaced; presence (k/n) is shown in badges. Red bold bracket = MWU FDR<0.05 (ΔCLR>0) or observed-only CLR limma FDR<0.05 (ΔCLR>0)."
    )
    fig.text(0.5, 0.022, footer, ha="center", va="bottom", fontsize=7.6, color="#444444")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.855, bottom=0.105)
    pdf.savefig(fig)
    plt.close(fig)


# ==========================================
# ORCHESTRATION
# ==========================================
def prepare_all_experiments(mq_all: dict, fp_all: dict, run_coda: bool) -> dict:
    """Build strictly separated per-engine, per-experiment matrices (and CLR if requested)."""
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

        clr_df, det_mask_df = (pd.DataFrame(), pd.DataFrame())
        simplex_d = 0
        if run_coda and not w_liv.empty:
            clr_df, det_mask_df = multiplicative_zero_replacement_and_clr(w_liv)
            simplex_d = len(clr_df)
            print(
                f"  [CoDA] {eng_key} {exp_key}: D={simplex_d} proteins x {clr_df.shape[1]} liver samples "
                f"(mean col CLR sum max |err|={np.nanmax(np.abs(clr_df.sum(axis=0).to_numpy())):.2e})"
            )

        exp_data[(eng_key, exp_key)] = {
            "liver_wide_raw": w_liv,
            "liver_cohorts": c_liv,
            "lb_wide_raw": lb_wide_raw,
            "lb_cohorts": lb_cohorts,
            "clr_df": clr_df,
            "det_mask_df": det_mask_df,
            "simplex_d": simplex_d,
        }

    return exp_data


def collect_target_stats_tsv(
    all_targets: list[dict],
    stats_lookup: dict,
    out_path: Path,
):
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
                    rec = st_df.loc[gene].to_dict()
                    row = {
                        "Gene": gene,
                        "Category": t["Category"],
                        "Engine": eng_key,
                        "Experiment": exp_key,
                        "Comparison": comp_name,
                        "IP3_BG_MQ": t["BG_MQ"],
                        "IP3_BG_FP": t["BG_FP"],
                    }
                    row.update(rec)
                    rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, sep="\t", index=False)
    print(f"Saved stats table: {out_path.resolve()} ({len(out_df)} rows)")


def main():
    parser = argparse.ArgumentParser(
        description="Plot per-experiment scatter+boxplots with presence badges (Conventional & CoDA/CLR versions)."
    )
    parser.add_argument("--mode", choices=["both", "conventional", "coda"], default="both")
    parser.add_argument("--set", dest="set_choice", choices=["all", "cross", "single"], default="all")
    parser.add_argument("--genes", nargs="+", default=None, help="Optional custom list of gene symbols to plot.")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--rscript", default=RSCRIPT_BIN)
    parser.add_argument("--no-lb", action="store_true", help="Omit IP3 LB negative-control boxes in Conventional plots.")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_conv = args.mode in ("both", "conventional")
    run_coda = args.mode in ("both", "coda")

    target_groups = load_target_sets(out_dir, args.set_choice, args.genes)
    all_targets = [t for _, _, tlist in target_groups for t in tlist]
    if not all_targets:
        raise SystemExit("No target proteins found to plot.")

    print("Loading cached MaxQuant and FragPipe (IM-MS) datasets...")
    mq_all = get_maxquant_datasets(cache_dir)
    fp_all = get_fragpipe_imms_datasets(cache_dir)

    exp_data = prepare_all_experiments(mq_all, fp_all, run_coda=run_coda)

    if run_conv:
        print("\nComputing Conventional (observed-only limma + Fisher) statistics...")
        conv_stats = {}
        for eng_key, _ in ENGINE_SPECS:
            for exp_key, _, _ in EXP_SPECS:
                payload = exp_data[(eng_key, exp_key)]
                for comp_name, g_case, g_ctrl in COMPARISONS_BY_EXP[exp_key]:
                    c_samps = payload["liver_cohorts"].get(g_case, [])
                    k_samps = payload["liver_cohorts"].get(g_ctrl, [])
                    conv_stats[(eng_key, exp_key, comp_name)] = compute_conventional_stats(
                        payload["liver_wide_raw"],
                        c_samps,
                        k_samps,
                        rscript_bin=args.rscript,
                        label=f"{eng_key}_{comp_name}",
                    )
        collect_target_stats_tsv(all_targets, conv_stats, out_dir / "Candidate_Stats_Conventional.tsv")

        for suffix, label, tlist in target_groups:
            pdf_path = out_dir / f"Candidate_ScatterBox_Conventional_{suffix}.pdf"
            with PdfPages(pdf_path) as pdf:
                for t in tlist:
                    _plot_protein_page(
                        pdf, t, mode="conventional", exp_data=exp_data,
                        stats_lookup=conv_stats, include_lb=(not args.no_lb),
                    )
            print(f"Saved Conventional PDF ({len(tlist)} pages, {label}): {pdf_path.resolve()}")

    if run_coda:
        print("\nComputing Compositional (CLR + MWU / limma BH-FDR) statistics...")
        coda_stats = {}
        for eng_key, _ in ENGINE_SPECS:
            for exp_key, _, _ in EXP_SPECS:
                payload = exp_data[(eng_key, exp_key)]
                for comp_name, g_case, g_ctrl in COMPARISONS_BY_EXP[exp_key]:
                    c_samps = payload["liver_cohorts"].get(g_case, [])
                    k_samps = payload["liver_cohorts"].get(g_ctrl, [])
                    coda_stats[(eng_key, exp_key, comp_name)] = compute_coda_stats(
                        payload["clr_df"],
                        payload["det_mask_df"],
                        c_samps,
                        k_samps,
                        rscript_bin=args.rscript,
                        label=f"{eng_key}_{comp_name}",
                    )
        collect_target_stats_tsv(all_targets, coda_stats, out_dir / "Candidate_Stats_Compositional_CLR.tsv")

        for suffix, label, tlist in target_groups:
            pdf_path = out_dir / f"Candidate_ScatterBox_Compositional_CLR_{suffix}.pdf"
            with PdfPages(pdf_path) as pdf:
                for t in tlist:
                    _plot_protein_page(
                        pdf, t, mode="coda", exp_data=exp_data,
                        stats_lookup=coda_stats, include_lb=False,
                    )
            print(f"Saved Compositional (CLR) PDF ({len(tlist)} pages, {label}): {pdf_path.resolve()}")

    print(f"\nDone. All outputs written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
