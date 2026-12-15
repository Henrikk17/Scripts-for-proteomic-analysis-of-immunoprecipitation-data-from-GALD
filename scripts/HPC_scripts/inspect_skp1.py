#!/usr/bin/env python3
"""
Standalone Diagnostic Script for SKP1 (or any target gene) in GALD IP-MS Data.

Evaluates whether a single-engine standout (default: SKP1) is a plausible biological
candidate or a quantification / match-between-runs / complex-carryover artifact by
extracting:
  1. Per-experiment & per-cohort detection rates (n/N), un-imputed log2 LFQ summary
     statistics, one-sided Fisher's exact p-values, and IP3 paired Liver vs. LB
     background metrics (MaxQuant, FragPipe LFQ-MBR, and FragPipe IP3 LFQ-no-MBR).
  2. Protein-group & isoform mapping (checking for multiple groups per gene),
     exact peptide sequences, peptide overlap across runs/engines, and confidence
     scores (MaxQuant PEP & Andromeda Score; FragPipe Peptide Probability).
  3. Raw proteinGroups.txt & combined_protein.tsv artifact checks (when raw paths
     are found or configured):
       - Raw Intensity vs. MaxLFQ Intensity (tests MaxLFQ min-ratio dropout in controls)
       - MaxQuant Identification type ('By MS/MS' vs. 'By matching') & MS/MS counts
       - FragPipe Spectral Count & Protein Probability & Coverage
       - MaxQuant Q-value, Score, Sequence coverage [%], Unique vs. Razor peptides
  4. Subject-level reproducibility across IP1-IP3 (tracks identical Subject_IDs).
  5. SCF E3 ubiquitin ligase complex co-enrichment check (CUL1, RBX1, CAND1, NEDD8,
     CDC34/UBE2R1, and any detected FBXO/FBXW/FBXL F-box partners).
  6. Multi-panel diagnostic PDF:
       - Page 1: Side-by-side MaxQuant vs. FragPipe un-imputed log2 LFQ boxplots
                 with jittered points, n/N annotations, and Fisher p-values across
                 IP1, IP2, IP3 Liver, and IP3 LB controls.
       - Page 2: IP3 paired Liver vs. matched LB slopegraphs (GALD vs. Non-GALD)
                 across MaxQuant, FragPipe MBR, and FragPipe no-MBR.
       - Page 3: Subject-level GALD reproducibility heatmap across IP1-IP3.

Usage (from data_analysis/ directory):
    python inspect_skp1.py
    python inspect_skp1.py --gene SKP1
    python inspect_skp1.py --gene UGP2
"""

import argparse
import inspect
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless mode for HPC
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, spearmanr

# Import existing pipeline loaders (expects execution from data_analysis/)
from helper_functions.master_data_handlers import (
    get_maxquant_datasets,
    get_fragpipe_imms_datasets,
)
from helper_functions.load_fragPipe_proteomic_data import load_fragPipe_proteomic_data

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 1000)

# ==========================================
# CONFIGURATION (matches main.py)
# ==========================================
OUT_DIR = Path("../plots/mq_vs_fragpipe_comparison")
CACHE_DIR = Path("../cache_master_pipeline")

FP_NO_MBR_R6_DIR = Path("/home/local/s215065/results/LFQ_no_MBR_IM-MS/run6_with_LB")
RUN6_ANNOT_FILE = Path(
    "/home/local/s215065/data_analysis/experiment_annotation/experiment_annotation_run6_R1344.tsv"
)
EXCLUDED_SAMPLES = {"sample_14", "sample_56"}

# Optional manual overrides for raw search-engine result folders (leave None for auto-discovery
# from helper_functions/master_data_handlers.py).
# Each entry should point to the folder containing proteinGroups.txt (or its parent containing txt/)
# for MaxQuant, or combined_protein.tsv for FragPipe.
RAW_MQ_DIRS = {
    "IP1": None,
    "IP2": None,
    "IP3": None,
}
RAW_FP_DIRS = {
    "IP1": None,
    "IP2": None,
    "IP3": None,
    "IP3_noMBR": FP_NO_MBR_R6_DIR,
}
RAW_ANNOT_FILES = {
    "IP1": None,
    "IP2": None,
    "IP3": RUN6_ANNOT_FILE,
}

# Core SCF E3 ubiquitin ligase partners + prefixes for F-box substrate adaptors
SCF_CORE_GENES = ["SKP1", "CUL1", "RBX1", "CAND1", "NEDD8", "CDC34", "UBE2R2", "UBE2D1", "UBE2D2", "UBE2D3", "BTRC", "FBXW11"]
FBOX_PREFIXES = ("FBXO", "FBXW", "FBXL")


# ==========================================
# LOGGING HELPER (prints to console & report file)
# ==========================================
class DualLogger:
    def __init__(self, report_path: Path):
        self.report_path = report_path
        self.lines = []

    def log(self, text: str = ""):
        print(text)
        self.lines.append(str(text))

    def save(self):
        self.report_path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


# ==========================================
# DATA CLEANING & MATCHING HELPERS
# ==========================================
def get_quant_col(df: pd.DataFrame) -> str:
    for col in ("Razor Intensity", "MaxLFQ Intensity", "Intensity"):
        if col in df.columns:
            return col
    raise KeyError(f"No recognized intensity column found in columns: {list(df.columns)}")


def normalize_group(grp_val) -> str:
    s = str(grp_val).strip()
    up = s.upper()
    if "SPOUSE" in up:
        return "GALD_spouse"
    if "HEALTHY" in up or "DONOR" in up or "CTRL" in up or "NORMAL" in up:
        return "Healthy donor"
    if "GALD" in up and "NON" not in up:
        return "GALD"
    return s


def extract_sample_num(s_name):
    cleaned = str(s_name).lower().replace("sample_", "").replace("sample", "").strip()
    m = re.search(r"(\d+)", cleaned)
    return int(m.group(1)) if m else None


def is_lb_row(sample_val, sample_type_val=None) -> bool:
    if sample_type_val is not None and pd.notna(sample_type_val):
        st = str(sample_type_val).strip().lower()
        if "buffer" in st or st == "lb" or " lb" in st or "_lb" in st:
            return True
        if "liver" in st or "lysate" in st:
            return False
    low = str(sample_val).strip().lower()
    if "_lb" in low or "buffer" in low or low.endswith("lb"):
        return True
    s_num = extract_sample_num(sample_val)
    return s_num is not None and 43 <= s_num <= 84


def filter_gene_rows(df: pd.DataFrame, target_gene: str) -> pd.DataFrame:
    """Match rows whose leading OR secondary semicolon-separated gene equals target_gene."""
    if df is None or df.empty or "Gene" not in df.columns:
        return pd.DataFrame()
    t_up = target_gene.strip().upper()
    gene_str = df["Gene"].fillna("").astype(str)
    mask = gene_str.apply(
        lambda x: any(tok.strip().upper() == t_up for tok in x.split(";"))
    )
    out = df[mask].copy()
    if not out.empty:
        out["Leading_Gene"] = out["Gene"].astype(str).str.split(";").str[0].str.strip()
        out["Is_Leading_Gene"] = out["Leading_Gene"].str.upper() == t_up
        if "Group" in out.columns:
            out["Group_Norm"] = out["Group"].map(normalize_group)
        if "Sample" in out.columns:
            out["Sample_str"] = out["Sample"].astype(str).str.strip()
            out = out[~out["Sample_str"].isin(EXCLUDED_SAMPLES)].copy()
    return out


def get_sample_metadata(prot_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-sample metadata (Sample, Group_Norm, Subject_ID, Is_LB) from full run table."""
    if prot_df is None or prot_df.empty or "Sample" not in prot_df.columns:
        return pd.DataFrame(columns=["Sample_str", "Group_Norm", "Subject_ID", "Is_LB"])

    df = prot_df.copy()
    df["Sample_str"] = df["Sample"].astype(str).str.strip()
    df = df[~df["Sample_str"].isin(EXCLUDED_SAMPLES)]

    cols = ["Sample_str"]
    for c in ("Group", "Sample_type", "Subject_ID", "Subject", "Donor_ID", "Donor", "Pair_ID"):
        if c in df.columns:
            cols.append(c)

    meta = df[cols].drop_duplicates(subset=["Sample_str"]).copy()
    meta["Group_Norm"] = meta["Group"].map(normalize_group) if "Group" in meta.columns else "Unknown"

    subj_col = next(
        (c for c in ("Subject_ID", "Subject", "Donor_ID", "Donor", "Pair_ID") if c in meta.columns),
        None,
    )
    if subj_col:
        s_clean = meta[subj_col].astype(str).str.strip()
        meta["Subject_ID"] = s_clean.where(~s_clean.str.lower().isin({"", "nan", "none", "na"}), np.nan)
    else:
        meta["Subject_ID"] = np.nan

    if "Sample_type" in meta.columns:
        meta["Is_LB"] = [
            is_lb_row(s, st) for s, st in zip(meta["Sample_str"], meta["Sample_type"])
        ]
    else:
        meta["Is_LB"] = [is_lb_row(s) for s in meta["Sample_str"]]

    # Fill missing Subject_ID for IP3 pairs using sample number offset (l_num + 42)
    def _fallback_subj(row):
        if pd.notna(row["Subject_ID"]):
            return str(row["Subject_ID"])
        s_num = extract_sample_num(row["Sample_str"])
        if s_num is None:
            return row["Sample_str"]
        if row["Is_LB"] and 43 <= s_num <= 84:
            return f"sample_{s_num - 42}"
        return f"sample_{s_num}"

    meta["Subject_Key"] = meta.apply(_fallback_subj, axis=1)
    return meta.sort_values("Sample_str").reset_index(drop=True)


def get_per_sample_gene_log2(prot_df: pd.DataFrame, target_gene: str):
    """
    Return (sample_series_log2, pg_summary_df) for target_gene using the same
    representative-protein-group rule as the main pipeline (most valid detections,
    then highest median intensity).
    """
    if prot_df is None or prot_df.empty:
        return pd.Series(dtype=float), pd.DataFrame()

    sub = filter_gene_rows(prot_df, target_gene)
    if sub.empty:
        return pd.Series(dtype=float), pd.DataFrame()

    qcol = get_quant_col(sub)
    sub[qcol] = pd.to_numeric(sub[qcol], errors="coerce")
    sub = sub[sub[qcol].notna() & (sub[qcol] > 0)].copy()
    if sub.empty:
        return pd.Series(dtype=float), pd.DataFrame()

    pg_col = "Protein Group" if "Protein Group" in sub.columns else ("Protein" if "Protein" in sub.columns else "Gene")

    pg_rows = []
    for pg_id, gdf in sub.groupby(pg_col):
        vals = np.log2(gdf[qcol].values)
        pg_rows.append({
            "Protein_Group": str(pg_id),
            "Leading_Gene": str(gdf["Leading_Gene"].iloc[0]),
            "Full_Gene_Field": str(gdf["Gene"].iloc[0]),
            "Is_Leading_Gene": bool(gdf["Is_Leading_Gene"].iloc[0]),
            "N_Detections": int(gdf["Sample_str"].nunique()),
            "Median_Log2_LFQ": float(np.median(vals)),
            "Mean_Log2_LFQ": float(np.mean(vals)),
        })
    pg_summary = pd.DataFrame(pg_rows).sort_values(
        by=["Is_Leading_Gene", "N_Detections", "Median_Log2_LFQ"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    # Pick representative protein group matching pipeline (leading gene first)
    rep_pg = pg_summary.iloc[0]["Protein_Group"]
    rep_df = sub[sub[pg_col].astype(str) == rep_pg].copy()
    # If duplicate sample rows exist within the same PG, keep max positive intensity
    ser = np.log2(rep_df.groupby("Sample_str")[qcol].max())
    return ser, pg_summary


def load_fp_no_mbr_r6():
    """Load FragPipe IP3 no-MBR data (if directory and annotation exist)."""
    if not FP_NO_MBR_R6_DIR.exists() or not RUN6_ANNOT_FILE.exists():
        return None, None
    prot, pep = load_fragPipe_proteomic_data(FP_NO_MBR_R6_DIR, RUN6_ANNOT_FILE)
    if prot is not None and "Sample" in prot.columns:
        prot = prot[~prot["Sample"].astype(str).isin(EXCLUDED_SAMPLES)].copy()
    if pep is not None and "Sample" in pep.columns:
        pep = pep[~pep["Sample"].astype(str).isin(EXCLUDED_SAMPLES)].copy()
    return prot, pep


# ==========================================
# AUTO-DISCOVERY OF RAW SEARCH FILES
# ==========================================
def discover_raw_paths():
    """
    Attempt to parse raw MaxQuant/FragPipe run paths and annotation files from
    helper_functions/master_data_handlers.py so raw artifact checks run without
    manual configuration. Explicit entries in RAW_MQ_DIRS / RAW_FP_DIRS take priority.
    """
    mq_dirs = dict(RAW_MQ_DIRS)
    fp_dirs = dict(RAW_FP_DIRS)
    annot_files = dict(RAW_ANNOT_FILES)

    try:
        import helper_functions.master_data_handlers as mdh
        src = inspect.getsource(mdh)
    except Exception:
        return mq_dirs, fp_dirs, annot_files

    run_to_ip = {"run4": "IP1", "run5": "IP2", "run6": "IP3"}

    # Match blocks like "run4": {"path": Path("..."), "annot": Path("...")}
    block_pat = re.compile(
        r'["\'](run[456])["\']\s*:\s*\{([^}]+)\}',
        flags=re.IGNORECASE | re.DOTALL,
    )
    path_pat = re.compile(r'["\']path["\']\s*:\s*(?:Path\()?["\']([^"\']+)["\']')
    annot_pat = re.compile(r'["\']annot["\']\s*:\s*(?:Path\()?["\']([^"\']+)["\']')

    for m in block_pat.finditer(src):
        run_key = m.group(1).lower()
        body = m.group(2)
        ip_label = run_to_ip.get(run_key)
        if not ip_label:
            continue

        pm = path_pat.search(body)
        am = annot_pat.search(body)
        if am and annot_files.get(ip_label) is None:
            cand_a = Path(am.group(1))
            if cand_a.exists():
                annot_files[ip_label] = cand_a

        if pm:
            cand_p = Path(pm.group(1))
            low = str(cand_p).lower()
            if "maxquant" in low or "mq" in low or (cand_p / "txt" / "proteinGroups.txt").exists() or (cand_p / "proteinGroups.txt").exists():
                if mq_dirs.get(ip_label) is None and cand_p.exists():
                    mq_dirs[ip_label] = cand_p
            else:
                if fp_dirs.get(ip_label) is None and cand_p.exists():
                    fp_dirs[ip_label] = cand_p

    return mq_dirs, fp_dirs, annot_files


def load_annotation_map(annot_path: Path):
    """Read an experiment annotation TSV into sample_id -> (Group_Norm, Is_LB)."""
    if annot_path is None or not Path(annot_path).exists():
        return {}
    df = pd.read_csv(annot_path, sep="\t")
    sample_col = next((c for c in ("Sample", "sample", "sample_name", "Sample_ID", "Experiment") if c in df.columns), df.columns[0])
    group_col = next((c for c in ("Group", "group", "condition", "Condition") if c in df.columns), None)
    type_col = next((c for c in ("Sample_type", "sample_type", "Type", "type") if c in df.columns), None)

    out = {}
    for _, r in df.iterrows():
        raw_s = str(r[sample_col]).strip()
        s_num = extract_sample_num(raw_s)
        s_key = f"sample_{s_num}" if s_num is not None else raw_s
        if s_key in EXCLUDED_SAMPLES:
            continue
        grp = normalize_group(r[group_col]) if group_col and pd.notna(r[group_col]) else "Unknown"
        lb = is_lb_row(s_key, r[type_col] if type_col else None)
        out[s_key] = (grp, lb)
    return out


# ==========================================
# RAW FILE ARTIFACT INSPECTORS
# ==========================================
def inspect_raw_maxquant(mq_dir: Path, annot_map: dict, target_gene: str, ip_label: str):
    """
    Inspect raw MaxQuant proteinGroups.txt for target_gene:
      - Q-value, Score, Sequence coverage [%], Unique vs. Razor+unique peptides
      - Raw Intensity > 0 vs. LFQ intensity > 0 per cohort (MaxLFQ dropout test!)
      - Identification type ('By MS/MS' vs. 'By matching') & MS/MS counts per cohort
    """
    if mq_dir is None:
        return []
    mq_dir = Path(mq_dir)
    pg_file = mq_dir / "proteinGroups.txt"
    if not pg_file.exists():
        pg_file = mq_dir / "txt" / "proteinGroups.txt"
    if not pg_file.exists():
        return []

    df = pd.read_csv(pg_file, sep="\t", low_memory=False)
    if "Potential contaminant" in df.columns:
        df = df[df["Potential contaminant"] != "+"]
    if "Reverse" in df.columns:
        df = df[df["Reverse"] != "+"]
    if "Only identified by site" in df.columns:
        df = df[df["Only identified by site"] != "+"]

    gene_col = "Gene names" if "Gene names" in df.columns else ("Gene" if "Gene" in df.columns else None)
    if gene_col is None:
        return []

    t_up = target_gene.upper()
    mask = df[gene_col].fillna("").astype(str).apply(
        lambda x: any(tok.strip().upper() == t_up for tok in x.split(";"))
    )
    hits = df[mask].copy()
    if hits.empty:
        return []

    lfq_cols = [c for c in df.columns if c.startswith("LFQ intensity ")]
    raw_cols = [c for c in df.columns if c.startswith("Intensity ") and not c.startswith("Intensity L") and not c.startswith("Intensity H")]
    idtype_cols = [c for c in df.columns if c.startswith("Identification type ")]
    msms_cols = [c for c in df.columns if c.startswith("MS/MS count ")]

    def _col_to_sample(col, prefix):
        tail = col[len(prefix):].strip()
        s_num = extract_sample_num(tail)
        return f"sample_{s_num}" if s_num is not None else tail

    rows = []
    for _, r in hits.iterrows():
        # Map per-sample stats
        sample_records = {}
        for c in lfq_cols:
            s = _col_to_sample(c, "LFQ intensity ")
            if s in EXCLUDED_SAMPLES:
                continue
            val = pd.to_numeric(r[c], errors="coerce")
            sample_records.setdefault(s, {})["lfq"] = float(val) if pd.notna(val) else 0.0
        for c in raw_cols:
            s = _col_to_sample(c, "Intensity ")
            if s in EXCLUDED_SAMPLES:
                continue
            val = pd.to_numeric(r[c], errors="coerce")
            sample_records.setdefault(s, {})["raw"] = float(val) if pd.notna(val) else 0.0
        for c in idtype_cols:
            s = _col_to_sample(c, "Identification type ")
            if s in EXCLUDED_SAMPLES:
                continue
            sample_records.setdefault(s, {})["idtype"] = str(r[c]).strip() if pd.notna(r[c]) else ""
        for c in msms_cols:
            s = _col_to_sample(c, "MS/MS count ")
            if s in EXCLUDED_SAMPLES:
                continue
            val = pd.to_numeric(r[c], errors="coerce")
            sample_records.setdefault(s, {})["msms"] = int(val) if pd.notna(val) else 0

        # Aggregate by cohort & liver/LB
        cohort_buckets = {}
        for s, rec in sample_records.items():
            grp, lb = annot_map.get(s, ("Unknown", is_lb_row(s)))
            bucket = f"{grp} ({'LB' if lb else 'Liver'})" if ip_label == "IP3" else grp
            cohort_buckets.setdefault(bucket, []).append(rec)

        for bucket, recs in sorted(cohort_buckets.items()):
            n_tot = len(recs)
            n_lfq = sum(1 for x in recs if x.get("lfq", 0.0) > 0)
            n_raw = sum(1 for x in recs if x.get("raw", 0.0) > 0)
            n_msms_id = sum(1 for x in recs if x.get("idtype", "").lower() == "by ms/ms")
            n_mbr_id = sum(1 for x in recs if x.get("idtype", "").lower() == "by matching")
            n_msms_cnt = sum(1 for x in recs if x.get("msms", 0) > 0)
            tot_msms = sum(x.get("msms", 0) for x in recs)
            raw_only_dropout = sum(1 for x in recs if x.get("raw", 0.0) > 0 and x.get("lfq", 0.0) <= 0)

            rows.append({
                "Experiment": ip_label,
                "Engine": "MaxQuant_Raw",
                "Protein_Group": str(r.get("Majority protein IDs", r.get("Protein IDs", ""))),
                "Gene_Field": str(r.get(gene_col, "")),
                "Q_value_or_Prob": r.get("Q-value", np.nan),
                "Score": r.get("Score", np.nan),
                "Coverage_Pct": r.get("Sequence coverage [%]", np.nan),
                "Unique_Peptides_Total": r.get("Unique peptides", np.nan),
                "Razor_Unique_Peptides_Total": r.get("Razor + unique peptides", np.nan),
                "Cohort": bucket,
                "N_Samples": n_tot,
                "LFQ_Pos": n_lfq,
                "RawInt_Pos": n_raw,
                "RawPos_LFQZero_Dropout": raw_only_dropout,
                "By_MSMS": n_msms_id,
                "By_Matching_MBR": n_mbr_id,
                "Samples_With_MSMS_gt0": n_msms_cnt,
                "Total_MSMS_or_SpC": tot_msms,
            })
    return rows


def inspect_raw_fragpipe(fp_dir: Path, annot_map: dict, target_gene: str, ip_label: str, engine_label: str):
    """
    Inspect raw FragPipe combined_protein.tsv for target_gene:
      - Protein Probability, Coverage, Indistinguishable Proteins
      - MaxLFQ Intensity > 0 vs. Intensity > 0 vs. Spectral Count > 0 per cohort
    """
    if fp_dir is None:
        return []
    fp_dir = Path(fp_dir)
    cp_file = fp_dir / "combined_protein.tsv"
    if not cp_file.exists():
        return []

    df = pd.read_csv(cp_file, sep="\t", low_memory=False)
    if "Gene" not in df.columns:
        return []

    t_up = target_gene.upper()
    mask = df["Gene"].fillna("").astype(str).apply(
        lambda x: any(tok.strip().upper() == t_up for tok in x.split(";"))
    )
    hits = df[mask].copy()
    if hits.empty:
        return []

    maxlfq_cols = [c for c in df.columns if c.endswith(" MaxLFQ Intensity")]
    raw_cols = [
        c for c in df.columns
        if c.endswith(" Intensity")
        and not c.endswith(" MaxLFQ Intensity")
        and not c.endswith(" Unique Intensity")
        and not c.endswith(" Total Intensity")
    ]
    spc_cols = [
        c for c in df.columns
        if c.endswith(" Spectral Count")
        and not c.endswith(" Unique Spectral Count")
        and not c.endswith(" Total Spectral Count")
    ]
    if not spc_cols:
        spc_cols = [c for c in df.columns if c.endswith(" Total Spectral Count")]

    def _col_to_sample(col, suffix):
        head = col[:-len(suffix)].strip()
        s_num = extract_sample_num(head)
        return f"sample_{s_num}" if s_num is not None else head

    rows = []
    for _, r in hits.iterrows():
        sample_records = {}
        for c in maxlfq_cols:
            s = _col_to_sample(c, " MaxLFQ Intensity")
            if s in EXCLUDED_SAMPLES:
                continue
            val = pd.to_numeric(r[c], errors="coerce")
            sample_records.setdefault(s, {})["lfq"] = float(val) if pd.notna(val) else 0.0
        for c in raw_cols:
            s = _col_to_sample(c, " Intensity")
            if s in EXCLUDED_SAMPLES:
                continue
            val = pd.to_numeric(r[c], errors="coerce")
            sample_records.setdefault(s, {})["raw"] = float(val) if pd.notna(val) else 0.0
        for c in spc_cols:
            suf = " Total Spectral Count" if c.endswith(" Total Spectral Count") else " Spectral Count"
            s = _col_to_sample(c, suf)
            if s in EXCLUDED_SAMPLES:
                continue
            val = pd.to_numeric(r[c], errors="coerce")
            sample_records.setdefault(s, {})["spc"] = int(val) if pd.notna(val) else 0

        cohort_buckets = {}
        for s, rec in sample_records.items():
            grp, lb = annot_map.get(s, ("Unknown", is_lb_row(s)))
            bucket = f"{grp} ({'LB' if lb else 'Liver'})" if ip_label.startswith("IP3") else grp
            cohort_buckets.setdefault(bucket, []).append(rec)

        indist = str(r.get("Indistinguishable Proteins", "")).strip()
        pg_desc = str(r.get("Protein", "")) + (f" [+{indist}]" if indist and indist.lower() != "nan" else "")

        for bucket, recs in sorted(cohort_buckets.items()):
            n_tot = len(recs)
            n_lfq = sum(1 for x in recs if x.get("lfq", 0.0) > 0)
            n_raw = sum(1 for x in recs if x.get("raw", 0.0) > 0)
            n_spc_pos = sum(1 for x in recs if x.get("spc", 0) > 0)
            tot_spc = sum(x.get("spc", 0) for x in recs)
            raw_only_dropout = sum(1 for x in recs if x.get("raw", 0.0) > 0 and x.get("lfq", 0.0) <= 0)
            mbr_like = sum(1 for x in recs if x.get("lfq", 0.0) > 0 and x.get("spc", 0) == 0)

            rows.append({
                "Experiment": ip_label,
                "Engine": engine_label,
                "Protein_Group": pg_desc,
                "Gene_Field": str(r.get("Gene", "")),
                "Q_value_or_Prob": r.get("Protein Probability", np.nan),
                "Score": np.nan,
                "Coverage_Pct": r.get("Coverage", np.nan),
                "Unique_Peptides_Total": r.get("Combined Unique Peptides", np.nan),
                "Razor_Unique_Peptides_Total": r.get("Combined Total Peptides", np.nan),
                "Cohort": bucket,
                "N_Samples": n_tot,
                "LFQ_Pos": n_lfq,
                "RawInt_Pos": n_raw,
                "RawPos_LFQZero_Dropout": raw_only_dropout,
                "By_MSMS": n_spc_pos,
                "By_Matching_MBR": mbr_like,
                "Samples_With_MSMS_gt0": n_spc_pos,
                "Total_MSMS_or_SpC": tot_spc,
            })
    return rows


# ==========================================
# SCF COMPLEX CO-ENRICHMENT CHECK
# ==========================================
def analyze_scf_complex(datasets, target_gene: str):
    """
    Check whether core SCF E3 ubiquitin ligase subunits (CUL1, RBX1, CAND1, NEDD8,
    CDC34, etc.) or F-box substrate adaptors (FBXO*, FBXW*, FBXL*) co-occur or
    correlate with target_gene across GALD samples.
    """
    rows = []
    for (ip_label, eng_label), prot_df in datasets.items():
        if prot_df is None or prot_df.empty or "Gene" not in prot_df.columns:
            continue
        meta = get_sample_metadata(prot_df)
        liver_meta = meta[~meta["Is_LB"]].copy()
        gald_samps = set(liver_meta.loc[liver_meta["Group_Norm"] == "GALD", "Sample_str"])
        ctrl_samps = set(liver_meta.loc[liver_meta["Group_Norm"] != "GALD", "Sample_str"])
        if not gald_samps:
            continue

        target_ser, _ = get_per_sample_gene_log2(prot_df, target_gene)
        target_gald_pos = {s for s in target_ser.index if s in gald_samps}

        df = prot_df.copy()
        df["Sample_str"] = df["Sample"].astype(str).str.strip()
        df = df[df["Sample_str"].isin(gald_samps | ctrl_samps)].copy()
        df["Lead_Gene"] = df["Gene"].fillna("").astype(str).str.split(";").str[0].str.strip().str.upper()

        scf_mask = df["Lead_Gene"].isin(SCF_CORE_GENES) | df["Lead_Gene"].str.startswith(FBOX_PREFIXES)
        scf_df = df[scf_mask].copy()
        if scf_df.empty:
            continue

        qcol = get_quant_col(scf_df)
        scf_df[qcol] = pd.to_numeric(scf_df[qcol], errors="coerce")
        scf_df = scf_df[scf_df[qcol].notna() & (scf_df[qcol] > 0)]

        for gene_u, gdf in scf_df.groupby("Lead_Gene"):
            g_ser = np.log2(gdf.groupby("Sample_str")[qcol].max())
            gald_det = {s for s in g_ser.index if s in gald_samps}
            ctrl_det = {s for s in g_ser.index if s in ctrl_samps}

            n_gald = len(gald_samps)
            n_ctrl = len(ctrl_samps)
            if n_ctrl > 0 and 0 < (len(gald_det) + len(ctrl_det)) < (n_gald + n_ctrl):
                _, p_f = fisher_exact(
                    [[len(gald_det), n_gald - len(gald_det)], [len(ctrl_det), n_ctrl - len(ctrl_det)]],
                    alternative="greater",
                )
            else:
                p_f = np.nan

            co_det = len(gald_det & target_gald_pos)
            # Spearman correlation across co-detected GALD samples
            shared = sorted(gald_det & target_gald_pos)
            if len(shared) >= 4 and gene_u != target_gene.upper():
                rho, rho_p = spearmanr(
                    [target_ser[s] for s in shared],
                    [g_ser[s] for s in shared],
                )
            else:
                rho, rho_p = np.nan, np.nan

            rows.append({
                "Experiment": ip_label,
                "Engine": eng_label,
                "SCF_Gene": gene_u,
                "Role": "Target" if gene_u == target_gene.upper() else ("Core SCF" if gene_u in SCF_CORE_GENES else "F-box"),
                "GALD_Det": f"{len(gald_det)}/{n_gald}",
                "NonGALD_Det": f"{len(ctrl_det)}/{n_ctrl}",
                "Fisher_p_GALD_vs_AllCtrl": p_f,
                "GALD_CoDet_With_Target": f"{co_det}/{len(target_gald_pos)}",
                "Spearman_rho_GALD": rho,
                "Spearman_p": rho_p,
            })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        by=["Experiment", "Engine", "Role", "Fisher_p_GALD_vs_AllCtrl", "SCF_Gene"],
        na_position="last",
    ).reset_index(drop=True)


# ==========================================
# VISUALIZATION (MULTI-PAGE DIAGNOSTIC PDF)
# ==========================================
def generate_diagnostic_plots(
    pdf_path: Path,
    target_gene: str,
    sample_intensity_records: list,
    ip3_paired_records: list,
    subj_matrix_df: pd.DataFrame,
):
    rng = np.random.default_rng(42)
    palette = {
        "GALD": "#b91c1c",
        "Healthy donor": "#2563eb",
        "GALD_spouse": "#d97706",
        "GALD (LB)": "#fca5a5",
        "Healthy donor (LB)": "#93c5fd",
        "GALD_spouse (LB)": "#fcd34d",
    }

    with PdfPages(pdf_path) as pdf:
        # ------------------------------------------------------------------
        # PAGE 1: Boxplots + Jittered Points (MaxQuant vs. FragPipe)
        # ------------------------------------------------------------------
        rec_df = pd.DataFrame(sample_intensity_records)
        if not rec_df.empty:
            fig, axes = plt.subplots(3, 2, figsize=(13, 13), sharey="row")
            fig.suptitle(
                f"{target_gene} Un-Imputed log2 LFQ Intensity Across Cohorts (MaxQuant vs. FragPipe)",
                fontsize=13,
                fontweight="bold",
                y=0.99,
            )

            panel_specs = [
                ("IP1", "MaxQuant", ["GALD", "Healthy donor"]),
                ("IP1", "FragPipe_MBR", ["GALD", "Healthy donor"]),
                ("IP2", "MaxQuant", ["GALD", "GALD_spouse"]),
                ("IP2", "FragPipe_MBR", ["GALD", "GALD_spouse"]),
                ("IP3", "MaxQuant", ["GALD", "Healthy donor", "GALD_spouse", "GALD (LB)", "Healthy donor (LB)", "GALD_spouse (LB)"]),
                ("IP3", "FragPipe_MBR", ["GALD", "Healthy donor", "GALD_spouse", "GALD (LB)", "Healthy donor (LB)", "GALD_spouse (LB)"]),
            ]

            for idx, (ip_lbl, eng_lbl, grp_order) in enumerate(panel_specs):
                ax = axes[idx // 2, idx % 2]
                sub = rec_df[(rec_df["Experiment"] == ip_lbl) & (rec_df["Engine"] == eng_lbl)]

                positions = np.arange(1, len(grp_order) + 1)
                box_data = []
                det_labels = []
                all_vals = []

                for g_lbl in grp_order:
                    g_sub = sub[sub["Plot_Group"] == g_lbl]
                    n_tot = len(g_sub)
                    vals = g_sub["Log2_LFQ"].dropna().values
                    box_data.append(vals)
                    det_labels.append(f"{len(vals)}/{n_tot}")
                    all_vals.extend(vals.tolist())

                # Draw boxes only for groups with >= 2 values
                for pos, vals, g_lbl in zip(positions, box_data, grp_order):
                    col = palette.get(g_lbl, "slategray")
                    if len(vals) >= 2:
                        bp = ax.boxplot(
                            [vals],
                            positions=[pos],
                            widths=0.45,
                            patch_artist=True,
                            showfliers=False,
                            medianprops=dict(color="black", linewidth=1.6),
                            boxprops=dict(facecolor=col, alpha=0.35, edgecolor=col, linewidth=1.2),
                            whiskerprops=dict(color=col, linewidth=1.1),
                            capprops=dict(color=col, linewidth=1.1),
                        )
                    if len(vals) >= 1:
                        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
                        ax.scatter(
                            np.full(len(vals), pos) + jitter,
                            vals,
                            color=col,
                            edgecolor="black",
                            linewidth=0.5,
                            s=38,
                            alpha=0.9,
                            zorder=4,
                        )

                # Y-axis range & n/N annotations
                if all_vals:
                    ymin, ymax = min(all_vals), max(all_vals)
                    pad = max(0.6, (ymax - ymin) * 0.22)
                    ax.set_ylim(ymin - pad * 0.6, ymax + pad * 1.1)
                    y_annot = ymax + pad * 0.55
                else:
                    ax.set_ylim(0, 1)
                    y_annot = 0.5
                    ax.text(0.5, 0.5, "Not detected", transform=ax.transAxes, ha="center", va="center", color="grey")

                for pos, dl in zip(positions, det_labels):
                    ax.text(pos, y_annot, f"n={dl}", ha="center", va="bottom", fontsize=8, fontweight="bold")

                # Compute quick Fisher p-value callout for Liver comparisons
                p_notes = []
                g_gald = sub[sub["Plot_Group"] == "GALD"]
                if len(g_gald) > 0:
                    c_pos = int(g_gald["Log2_LFQ"].notna().sum())
                    c_tot = len(g_gald)
                    for ctrl_name, short in [("Healthy donor", "vs Healthy"), ("GALD_spouse", "vs Spouse")]:
                        g_ctrl = sub[sub["Plot_Group"] == ctrl_name]
                        if len(g_ctrl) > 0:
                            k_pos = int(g_ctrl["Log2_LFQ"].notna().sum())
                            k_tot = len(g_ctrl)
                            if 0 < (c_pos + k_pos) < (c_tot + k_tot):
                                _, pf = fisher_exact([[c_pos, c_tot - c_pos], [k_pos, k_tot - k_pos]], alternative="greater")
                                p_notes.append(f"{short}: p={pf:.3g}")
                            else:
                                p_notes.append(f"{short}: p=1.0")

                if ip_lbl == "IP3":
                    ax.axvline(3.5, color="grey", linestyle="--", linewidth=0.9, alpha=0.7)

                ax.set_xticks(positions)
                ax.set_xticklabels([g.replace("Healthy donor", "Healthy").replace("GALD_spouse", "Spouse") for g in grp_order], fontsize=8, rotation=18, ha="right")
                title_suffix = f"  [{'; '.join(p_notes)}]" if p_notes else ""
                ax.set_title(f"{ip_lbl} — {eng_lbl}{title_suffix}", fontsize=9.5, fontweight="bold")
                if idx % 2 == 0:
                    ax.set_ylabel("Un-imputed log2 LFQ Intensity", fontsize=9)
                ax.grid(axis="y", linestyle=":", alpha=0.4)

            plt.tight_layout(rect=[0, 0, 1, 0.97])
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 2: IP3 Paired Liver vs. Matched LB Slopegraphs
        # ------------------------------------------------------------------
        pair_df = pd.DataFrame(ip3_paired_records)
        if not pair_df.empty:
            engines_present = [e for e in ("MaxQuant", "FragPipe_MBR", "FragPipe_noMBR") if e in pair_df["Engine"].unique()]
            n_eng = len(engines_present)
            fig, axes = plt.subplots(n_eng, 2, figsize=(11, 3.8 * n_eng), squeeze=False)
            fig.suptitle(
                f"{target_gene} IP3 Paired Fetal Liver Lysate vs. Matched Lysis Buffer (LB)",
                fontsize=12.5,
                fontweight="bold",
                y=0.995,
            )

            for row_i, eng in enumerate(engines_present):
                for col_i, cohort in enumerate(("GALD", "Non-GALD")):
                    ax = axes[row_i, col_i]
                    sub = pair_df[(pair_df["Engine"] == eng) & (pair_df["Cohort"] == cohort)]
                    obs_vals = pd.concat([sub["Liver_Log2"], sub["LB_Log2"]]).dropna()
                    if not obs_vals.empty:
                        ymin, ymax = float(obs_vals.min()), float(obs_vals.max())
                        pad = max(0.8, (ymax - ymin) * 0.25)
                        nd_y = ymin - pad * 0.85
                        ax.set_ylim(nd_y - pad * 0.35, ymax + pad * 0.4)
                    else:
                        nd_y = 0.0
                        ax.set_ylim(-1, 2)

                    ax.axhline(nd_y, color="lightgrey", linestyle="--", linewidth=0.9)
                    ax.text(0.5, nd_y, "Not detected (ND)", ha="center", va="bottom", fontsize=7.5, color="grey")

                    n_both = n_lo = n_bo = n_none = 0
                    for _, pr in sub.iterrows():
                        lv = pr["Liver_Log2"]
                        bv = pr["LB_Log2"]
                        has_l = pd.notna(lv)
                        has_b = pd.notna(bv)
                        if has_l and has_b:
                            n_both += 1
                            y0, y1, col_line, ls = lv, bv, "#1f2937", "-"
                        elif has_l:
                            n_lo += 1
                            y0, y1, col_line, ls = lv, nd_y, "#b91c1c", "--"
                        elif has_b:
                            n_bo += 1
                            y0, y1, col_line, ls = nd_y, bv, "#2563eb", "--"
                        else:
                            n_none += 1
                            continue
                        ax.plot([0, 1], [y0, y1], color=col_line, linestyle=ls, alpha=0.65, linewidth=1.1)
                        ax.scatter([0], [y0], color="#b91c1c" if has_l else "lightgrey", edgecolor="black", s=34, zorder=4)
                        ax.scatter([1], [y1], color="#2563eb" if has_b else "lightgrey", edgecolor="black", s=34, zorder=4)

                    mc_p = binomtest(n_lo, n_lo + n_bo, 0.5, alternative="two-sided").pvalue if (n_lo + n_bo) > 0 else np.nan
                    mc_str = f"McNemar p={mc_p:.3g}" if pd.notna(mc_p) else "McNemar p=NA"
                    ax.set_xticks([0, 1])
                    ax.set_xticklabels(["Liver Lysate", "Matched LB"], fontsize=9)
                    ax.set_xlim(-0.25, 1.25)
                    ax.set_title(
                        f"{eng} — {cohort} (n={len(sub)})\nBoth={n_both}, LiverOnly={n_lo}, LBOnly={n_bo}, Neither={n_none} | {mc_str}",
                        fontsize=8.5,
                    )
                    if col_i == 0:
                        ax.set_ylabel("Un-imputed log2 LFQ", fontsize=8.5)
                    ax.grid(axis="y", linestyle=":", alpha=0.4)

            plt.tight_layout(rect=[0, 0, 1, 0.96])
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 3: GALD Subject-Level Reproducibility Heatmap
        # ------------------------------------------------------------------
        if subj_matrix_df is not None and not subj_matrix_df.empty:
            gald_mat = subj_matrix_df[subj_matrix_df["Group_Norm"] == "GALD"].copy()
            val_cols = [c for c in gald_mat.columns if c not in ("Subject_Key", "Group_Norm", "MQ_Liver_Runs_Det", "FP_Liver_Runs_Det")]
            if not gald_mat.empty and val_cols:
                mat = gald_mat.set_index("Subject_Key")[val_cols].astype(float)
                fig, ax = plt.subplots(figsize=(max(8, 1.15 * len(val_cols)), max(5, 0.42 * len(mat))))
                cmap = plt.cm.YlOrRd.copy()
                cmap.set_bad(color="#e5e7eb")
                masked = np.ma.masked_invalid(mat.values)
                im = ax.imshow(masked, aspect="auto", cmap=cmap)

                ax.set_xticks(np.arange(len(val_cols)))
                ax.set_xticklabels(val_cols, rotation=30, ha="right", fontsize=8.5)
                ax.set_yticks(np.arange(len(mat.index)))
                ax.set_yticklabels(mat.index.tolist(), fontsize=8.5)

                for i in range(mat.shape[0]):
                    for j in range(mat.shape[1]):
                        v = mat.values[i, j]
                        txt = f"{v:.1f}" if np.isfinite(v) else "ND"
                        ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="black" if np.isfinite(v) else "#6b7280")

                cbar = fig.colorbar(im, ax=ax, shrink=0.8)
                cbar.set_label("Un-imputed log2 LFQ Intensity", fontsize=9)
                ax.set_title(
                    f"{target_gene} Subject-Level Reproducibility Across GALD Mothers (IP1–IP3)",
                    fontsize=11,
                    fontweight="bold",
                )
                plt.tight_layout()
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)


# ==========================================
# MAIN ORCHESTRATION
# ==========================================
def run_diagnostic(target_gene: str):
    diag_dir = OUT_DIR / f"{target_gene.lower()}_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    logger = DualLogger(diag_dir / f"{target_gene}_Diagnostic_Report.txt")

    logger.log("=" * 80)
    logger.log(f"STANDALONE DIAGNOSTIC REPORT FOR: {target_gene}")
    logger.log("=" * 80)

    # 1. Load cached MaxQuant + FragPipe IM-MS datasets + FragPipe IP3 no-MBR
    logger.log("\n[1] Loading cached MaxQuant, FragPipe (IM-MS MBR), and FragPipe IP3 (no-MBR) datasets...")
    mq_all = get_maxquant_datasets(CACHE_DIR)
    fp_all = get_fragpipe_imms_datasets(CACHE_DIR)
    fp_nombr_prot, fp_nombr_pep = load_fp_no_mbr_r6()

    if fp_nombr_prot is None:
        logger.log(f"  ⚠️ FragPipe IP3 no-MBR directory not found at {FP_NO_MBR_R6_DIR}; skipping no-MBR checks.")

    run_datasets = {
        ("IP1", "MaxQuant"): mq_all["run4_no_LB"],
        ("IP2", "MaxQuant"): mq_all["run5_no_LB"],
        ("IP3", "MaxQuant"): mq_all["run6_with_LB"],
        ("IP1", "FragPipe_MBR"): fp_all["run4"],
        ("IP2", "FragPipe_MBR"): fp_all["run5"],
        ("IP3", "FragPipe_MBR"): fp_all["run6_with_LB"],
    }
    if fp_nombr_prot is not None:
        run_datasets[("IP3", "FragPipe_noMBR")] = {"prot": fp_nombr_prot, "pep": fp_nombr_pep}

    # 2. Check existing pipeline output tables for exact FDR / McNemar / limma stats
    logger.log(f"\n[2] Checking exported pipeline tables in {OUT_DIR} for {target_gene}...")
    for fname in (
        "MaxQuant_Enriched_Proteins.txt",
        "FragPipe_IMMS_Enriched_Proteins.txt",
        "MaxQuant_Background_LB_vs_Liver_Separated.tsv",
        "FragPipe_IMMS_noMBR_R6_Background_LB_vs_Liver_Separated.tsv",
        "MASTER_SingleEngine_Standouts.tsv",
    ):
        fpath = OUT_DIR / fname
        if fpath.exists():
            tdf = pd.read_csv(fpath, sep="\t")
            if "Gene" in tdf.columns:
                hit = tdf[tdf["Gene"].astype(str).str.upper() == target_gene.upper()]
                logger.log(f"\n  --- {fname} ({len(hit)} row(s)) ---")
                if not hit.empty:
                    logger.log(hit.to_string(index=False))
                else:
                    logger.log("  (Not present)")

    # 3. Per-experiment & per-cohort detections, intensities, Fisher p-values, and Protein Groups
    logger.log(f"\n[3] Per-experiment protein groups, cohort detection counts, and log2 LFQ summaries for {target_gene}...")
    cohort_rows = []
    pg_all_rows = []
    sample_intensity_records = []
    ip3_paired_records = []
    subj_intensity_map = {}  # (Subject_Key, Group_Norm) -> {col_label: val}

    for (ip_lbl, eng_lbl), d_obj in run_datasets.items():
        prot_df = d_obj.get("prot")
        if prot_df is None or prot_df.empty:
            continue

        meta = get_sample_metadata(prot_df)
        ser_log2, pg_sum = get_per_sample_gene_log2(prot_df, target_gene)

        if not pg_sum.empty:
            pg_sum_copy = pg_sum.copy()
            pg_sum_copy.insert(0, "Engine", eng_lbl)
            pg_sum_copy.insert(0, "Experiment", ip_lbl)
            pg_all_rows.append(pg_sum_copy)

        meta["Log2_LFQ"] = meta["Sample_str"].map(ser_log2.to_dict())
        meta["Plot_Group"] = np.where(meta["Is_LB"], meta["Group_Norm"] + " (LB)", meta["Group_Norm"])

        for _, mr in meta.iterrows():
            sample_intensity_records.append({
                "Experiment": ip_lbl,
                "Engine": eng_lbl,
                "Sample_str": mr["Sample_str"],
                "Subject_Key": mr["Subject_Key"],
                "Group_Norm": mr["Group_Norm"],
                "Is_LB": bool(mr["Is_LB"]),
                "Plot_Group": mr["Plot_Group"],
                "Log2_LFQ": mr["Log2_LFQ"],
            })

            # Populate subject reproducibility map (Liver + IP3 LB)
            col_tag = f"{eng_lbl}_{ip_lbl}_{'LB' if mr['Is_LB'] else 'Liver'}"
            key = (mr["Subject_Key"], mr["Group_Norm"])
            subj_intensity_map.setdefault(key, {})[col_tag] = mr["Log2_LFQ"]

        # Summarize each cohort & sample type
        for (grp, is_lb), gdf in meta.groupby(["Group_Norm", "Is_LB"]):
            vals = gdf["Log2_LFQ"].dropna()
            cohort_rows.append({
                "Experiment": ip_lbl,
                "Engine": eng_lbl,
                "Sample_Type": "LB" if is_lb else "Liver",
                "Cohort": grp,
                "Detected": int(len(vals)),
                "Total": int(len(gdf)),
                "Det_Pct": round(100.0 * len(vals) / max(len(gdf), 1), 1),
                "Mean_Log2_LFQ": round(float(vals.mean()), 3) if len(vals) > 0 else np.nan,
                "Median_Log2_LFQ": round(float(vals.median()), 3) if len(vals) > 0 else np.nan,
                "SD_Log2_LFQ": round(float(vals.std(ddof=1)), 3) if len(vals) > 1 else np.nan,
                "Min_Log2_LFQ": round(float(vals.min()), 3) if len(vals) > 0 else np.nan,
                "Max_Log2_LFQ": round(float(vals.max()), 3) if len(vals) > 0 else np.nan,
            })

        # Compute exact Fisher tests for Liver comparisons
        liver_m = meta[~meta["Is_LB"]]
        gald_l = liver_m[liver_m["Group_Norm"] == "GALD"]
        if len(gald_l) > 0:
            cp = int(gald_l["Log2_LFQ"].notna().sum())
            nc = len(gald_l)
            for ctrl_grp in ("Healthy donor", "GALD_spouse"):
                ctrl_l = liver_m[liver_m["Group_Norm"] == ctrl_grp]
                if len(ctrl_l) > 0:
                    kp = int(ctrl_l["Log2_LFQ"].notna().sum())
                    nk = len(ctrl_l)
                    pf = (
                        fisher_exact([[cp, nc - cp], [kp, nk - kp]], alternative="greater")[1]
                        if 0 < (cp + kp) < (nc + nk)
                        else 1.0
                    )
                    logger.log(
                        f"  Fisher [{ip_lbl} | {eng_lbl:14s} | GALD vs {ctrl_grp:13s}]: "
                        f"GALD={cp}/{nc} vs Ctrl={kp}/{nk} -> one-sided p={pf:.4g}"
                    )

        # Build IP3 paired Liver vs. LB records
        if ip_lbl == "IP3":
            liver_by_subj = meta[~meta["Is_LB"]].set_index("Subject_Key")
            lb_by_subj = meta[meta["Is_LB"]].set_index("Subject_Key")
            shared_subjs = sorted(set(liver_by_subj.index) & set(lb_by_subj.index))
            for sk in shared_subjs:
                grp = liver_by_subj.loc[sk, "Group_Norm"]
                if isinstance(grp, pd.Series):
                    grp = grp.iloc[0]
                lv = liver_by_subj.loc[sk, "Log2_LFQ"]
                bv = lb_by_subj.loc[sk, "Log2_LFQ"]
                if isinstance(lv, pd.Series):
                    lv = lv.dropna().iloc[0] if lv.notna().any() else np.nan
                if isinstance(bv, pd.Series):
                    bv = bv.dropna().iloc[0] if bv.notna().any() else np.nan
                ip3_paired_records.append({
                    "Engine": eng_lbl,
                    "Subject_Key": sk,
                    "Cohort": "GALD" if grp == "GALD" else "Non-GALD",
                    "Group_Norm": grp,
                    "Liver_Log2": lv,
                    "LB_Log2": bv,
                    "Diff_Liver_minus_LB": (lv - bv) if (pd.notna(lv) and pd.notna(bv)) else np.nan,
                })

    cohort_df = pd.DataFrame(cohort_rows)
    cohort_df.to_csv(diag_dir / f"{target_gene}_Cohort_Detections_and_Stats.tsv", sep="\t", index=False)
    logger.log("\n  --- Cohort Detection & Un-Imputed log2 LFQ Summary ---")
    logger.log(cohort_df.to_string(index=False))

    if pg_all_rows:
        pg_df = pd.concat(pg_all_rows, ignore_index=True)
        pg_df.to_csv(diag_dir / f"{target_gene}_ProteinGroups.tsv", sep="\t", index=False)
        logger.log(f"\n  --- Protein Groups Mapping to {target_gene} (check for isoforms / multiple PGs) ---")
        logger.log(pg_df.to_string(index=False))

    # 4. Peptide-level evidence (sequences, scores/probabilities, cross-engine overlap)
    logger.log(f"\n[4] Peptide-level evidence for {target_gene} (sequences, probabilities/PEP, GALD vs. control counts)...")
    pep_rows = []
    for (ip_lbl, eng_lbl), d_obj in run_datasets.items():
        pep_df = d_obj.get("pep")
        if pep_df is None or pep_df.empty:
            continue
        psub = filter_gene_rows(pep_df, target_gene)
        if psub.empty or "Peptide Sequence" not in psub.columns:
            continue

        psub["Is_LB"] = [
            is_lb_row(s, st) for s, st in zip(
                psub["Sample_str"],
                psub["Sample_type"] if "Sample_type" in psub.columns else [None] * len(psub),
            )
        ]

        score_col = next((c for c in ("Peptide Probability", "Score") if c in psub.columns), None)
        pep_err_col = "PEP" if "PEP" in psub.columns else None

        for seq, sdf in psub.groupby("Peptide Sequence"):
            liv = sdf[~sdf["Is_LB"]]
            lb = sdf[sdf["Is_LB"]]
            gald_n = int(liv.loc[liv["Group_Norm"] == "GALD", "Sample_str"].nunique()) if "Group_Norm" in liv.columns else 0
            hlth_n = int(liv.loc[liv["Group_Norm"] == "Healthy donor", "Sample_str"].nunique()) if "Group_Norm" in liv.columns else 0
            sp_n = int(liv.loc[liv["Group_Norm"] == "GALD_spouse", "Sample_str"].nunique()) if "Group_Norm" in liv.columns else 0
            lb_n = int(lb["Sample_str"].nunique())

            score_val = pd.to_numeric(sdf[score_col], errors="coerce").max() if score_col else np.nan
            pep_val = pd.to_numeric(sdf[pep_err_col], errors="coerce").min() if pep_err_col else np.nan

            pep_rows.append({
                "Experiment": ip_lbl,
                "Engine": eng_lbl,
                "Peptide_Sequence": str(seq).strip(),
                "Length": len(str(seq).strip()),
                "Protein_Group": str(sdf["Protein Group"].iloc[0]) if "Protein Group" in sdf.columns else "",
                "GALD_Liver_Det": gald_n,
                "Healthy_Liver_Det": hlth_n,
                "Spouse_Liver_Det": sp_n,
                "LB_Ctrl_Det": lb_n,
                "Max_Prob_or_AndromedaScore": score_val,
                "Min_MQ_PEP": pep_val,
            })

    if pep_rows:
        pep_summary_df = pd.DataFrame(pep_rows).sort_values(
            by=["Experiment", "Engine", "GALD_Liver_Det", "Peptide_Sequence"],
            ascending=[True, True, False, True],
        )
        pep_summary_df.to_csv(diag_dir / f"{target_gene}_Peptides.tsv", sep="\t", index=False)
        logger.log(pep_summary_df.to_string(index=False))

        mq_seqs = set(pep_summary_df.loc[pep_summary_df["Engine"] == "MaxQuant", "Peptide_Sequence"])
        fp_seqs = set(pep_summary_df.loc[pep_summary_df["Engine"].str.startswith("FragPipe"), "Peptide_Sequence"])
        logger.log(
            f"\n  Unique peptide sequences -> MaxQuant: {len(mq_seqs)} | FragPipe: {len(fp_seqs)} | "
            f"Shared across both engines: {len(mq_seqs & fp_seqs)} ({sorted(mq_seqs & fp_seqs)})"
        )
    else:
        logger.log(f"  No peptide rows matched {target_gene} in cached peptide tables.")

    # 5. Subject-level reproducibility matrix
    logger.log(f"\n[5] Subject-level reproducibility matrix for {target_gene} (tracking Subject_ID across IP1–IP3)...")
    subj_rows = []
    col_order = [
        "MaxQuant_IP1_Liver", "MaxQuant_IP2_Liver", "MaxQuant_IP3_Liver", "MaxQuant_IP3_LB",
        "FragPipe_MBR_IP1_Liver", "FragPipe_MBR_IP2_Liver", "FragPipe_MBR_IP3_Liver", "FragPipe_MBR_IP3_LB",
        "FragPipe_noMBR_IP3_Liver", "FragPipe_noMBR_IP3_LB",
    ]
    for (sk, grp), vals_dict in sorted(subj_intensity_map.items(), key=lambda x: (x[0][1] != "GALD", x[0][1], x[0][0])):
        row = {"Subject_Key": sk, "Group_Norm": grp}
        for c in col_order:
            if any(c in vd for vd in subj_intensity_map.values()):
                row[c] = round(vals_dict[c], 2) if (c in vals_dict and pd.notna(vals_dict[c])) else np.nan
        mq_runs_det = sum(1 for c in ("MaxQuant_IP1_Liver", "MaxQuant_IP2_Liver", "MaxQuant_IP3_Liver") if pd.notna(row.get(c, np.nan)))
        fp_runs_det = sum(1 for c in ("FragPipe_MBR_IP1_Liver", "FragPipe_MBR_IP2_Liver", "FragPipe_MBR_IP3_Liver") if pd.notna(row.get(c, np.nan)))
        row["MQ_Liver_Runs_Det"] = mq_runs_det
        row["FP_Liver_Runs_Det"] = fp_runs_det
        subj_rows.append(row)

    subj_df = pd.DataFrame(subj_rows)
    subj_df.to_csv(diag_dir / f"{target_gene}_Subject_Reproducibility_Matrix.tsv", sep="\t", index=False)
    gald_subj_df = subj_df[subj_df["Group_Norm"] == "GALD"]
    logger.log("  --- GALD Mothers Subject-by-Run Matrix (un-imputed log2 LFQ) ---")
    logger.log(gald_subj_df.to_string(index=False))

    # 6. Raw MaxQuant proteinGroups.txt & FragPipe combined_protein.tsv artifact check
    logger.log(f"\n[6] Raw file artifact check (Raw Intensity vs. MaxLFQ dropout, MS/MS vs. MBR matching, Q-value/Prob/Coverage)...")
    mq_dirs, fp_dirs, annot_files = discover_raw_paths()
    raw_rows = []
    for ip_lbl in ("IP1", "IP2", "IP3"):
        amap = load_annotation_map(annot_files.get(ip_lbl))
        if mq_dirs.get(ip_lbl):
            raw_rows.extend(inspect_raw_maxquant(mq_dirs[ip_lbl], amap, target_gene, ip_lbl))
        else:
            logger.log(f"  ℹ️ Raw MaxQuant dir for {ip_lbl} not auto-detected (set RAW_MQ_DIRS['{ip_lbl}'] to enable).")
        if fp_dirs.get(ip_lbl):
            raw_rows.extend(inspect_raw_fragpipe(fp_dirs[ip_lbl], amap, target_gene, ip_lbl, "FragPipe_MBR_Raw"))
        else:
            logger.log(f"  ℹ️ Raw FragPipe dir for {ip_lbl} not auto-detected (set RAW_FP_DIRS['{ip_lbl}'] to enable).")

    if fp_dirs.get("IP3_noMBR") and Path(fp_dirs["IP3_noMBR"]).exists():
        amap_r6 = load_annotation_map(annot_files.get("IP3"))
        raw_rows.extend(inspect_raw_fragpipe(fp_dirs["IP3_noMBR"], amap_r6, target_gene, "IP3", "FragPipe_noMBR_Raw"))

    if raw_rows:
        raw_df = pd.DataFrame(raw_rows)
        raw_df.to_csv(diag_dir / f"{target_gene}_RawFile_Artifact_Check.tsv", sep="\t", index=False)
        logger.log(raw_df.to_string(index=False))
    else:
        logger.log("  (No raw proteinGroups.txt / combined_protein.tsv rows extracted; configure RAW_MQ_DIRS/RAW_FP_DIRS if needed.)")

    # 7. SCF E3 ubiquitin ligase complex co-enrichment check
    logger.log(f"\n[7] SCF complex co-enrichment check (CUL1, RBX1, CAND1, NEDD8, CDC34, FBXO/FBXW/FBXL)...")
    scf_datasets = {k: v["prot"] for k, v in run_datasets.items() if k[1] in ("MaxQuant", "FragPipe_MBR")}
    scf_df = analyze_scf_complex(scf_datasets, target_gene)
    if not scf_df.empty:
        scf_df.to_csv(diag_dir / f"{target_gene}_SCF_Complex_CoEnrichment.tsv", sep="\t", index=False)
        logger.log(scf_df.to_string(index=False))
    else:
        logger.log("  No SCF complex subunits detected.")

    # 8. Multi-panel diagnostic PDF
    pdf_path = diag_dir / f"{target_gene}_Diagnostic_Plots.pdf"
    generate_diagnostic_plots(pdf_path, target_gene, sample_intensity_records, ip3_paired_records, subj_df)
    logger.log(f"\n✅ Saved diagnostic plots to: {pdf_path.resolve()}")
    logger.log(f"✅ Saved full text report & TSV tables to: {diag_dir.resolve()}")
    logger.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone IP-MS diagnostic script for SKP1 (or any target gene).")
    parser.add_argument("--gene", type=str, default="SKP1", help="Target gene symbol (default: SKP1)")
    args = parser.parse_args()
    run_diagnostic(args.gene)
