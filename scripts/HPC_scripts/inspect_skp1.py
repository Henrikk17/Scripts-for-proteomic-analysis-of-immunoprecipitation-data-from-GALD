#!/usr/bin/env python3
"""
Detailed Peptide-Level Diagnostic Extractor for SKP1 (or any target gene).

Extracts from the cached MaxQuant, FragPipe (IM-MS MBR), and FragPipe IP3 (no-MBR)
datasets:
  1. Every peptide sequence mapped to SKP1 / its protein group, with exact amino acid
     coordinates on canonical human SKP1 (UniProt P63208, 163 aa).
  2. Cohort-level detection counts AND a full sample-by-peptide detection matrix
     showing how many SKP1 peptides were detected in every individual sample across
     IP1, IP2, IP3 (Liver), and IP3 (Lysis Buffer controls).
  3. Peptide identification scores (MaxQuant Andromeda Score & PEP; FragPipe
     Peptide Probability / Probability if present in cache or raw peptide files).
  4. Peptide-level LFQ intensity compared directly against the experiment & cohort
     mean and median peptide LFQ intensity (log2 scale, percentile rank, robust Z,
     and boolean Above_Mean_Peptide_LFQ flag) to assess enrichment at the peptide level.
  5. Protein-group membership and exact non-redundant sequence coverage (%) per
     experiment, engine, and cohort (relative to canonical P63208, 163 aa).

Usage (from data_analysis/ directory):
    python extract_skp1_peptides.py
    python extract_skp1_peptides.py --gene SKP1
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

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
# CONFIGURATION
# ==========================================
OUT_DIR = Path("../plots/mq_vs_fragpipe_comparison")
CACHE_DIR = Path("../cache_master_pipeline")
FP_NO_MBR_R6_DIR = Path("/home/local/s215065/results/LFQ_no_MBR_IM-MS/run6_with_LB")
RUN6_ANNOT_FILE = Path(
    "/home/local/s215065/data_analysis/experiment_annotation/experiment_annotation_run6_R1344.tsv"
)
EXCLUDED_SAMPLES = {"sample_14", "sample_56"}

# Canonical UniProt P63208 (SKP1_HUMAN, 163 aa) for exact coordinate & coverage calculation
CANONICAL_SEQUENCES = {
    "SKP1": (
        "MPSIKLQSSDGEIFEVDVEIAKQSVTIKTMLEDLGMDDEGDDDPVPLPNVNAAILKK"
        "VIQWCTHHKDDPPPPEDDENKEK"
        "RTDDIPVWDQEFLKVDQGTLFELILAANYLDIKGLLDVTCK"
        "TVANMIKGKTPEEIRKTFNIKNDFTEEEEAQVRKENQWCEEK"
    ),
}


# ==========================================
# HELPERS
# ==========================================
def get_quant_col(df: pd.DataFrame) -> str:
    for col in ("Razor Intensity", "MaxLFQ Intensity", "Intensity"):
        if col in df.columns:
            return col
    raise KeyError(f"No recognized intensity column in {list(df.columns)}")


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


def prep_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out["Sample_str"] = out["Sample"].astype(str).str.strip()
    out = out[~out["Sample_str"].isin(EXCLUDED_SAMPLES)].copy()
    if "Group" in out.columns:
        out["Group_Norm"] = out["Group"].map(normalize_group)
    else:
        out["Group_Norm"] = "Unknown"
    st_vals = out["Sample_type"] if "Sample_type" in out.columns else [None] * len(out)
    out["Is_LB"] = [is_lb_row(s, st) for s, st in zip(out["Sample_str"], st_vals)]
    out["Cohort_Label"] = np.where(out["Is_LB"], out["Group_Norm"] + " (LB)", out["Group_Norm"])
    return out


def match_target_gene(df: pd.DataFrame, target_gene: str) -> pd.DataFrame:
    if df.empty or "Gene" not in df.columns:
        return pd.DataFrame()
    t_up = target_gene.strip().upper()
    mask = df["Gene"].fillna("").astype(str).apply(
        lambda x: any(tok.strip().upper() == t_up for tok in x.split(";"))
    )
    return df[mask].copy()


def calc_coverage(seqs, ref_seq: str):
    if not ref_seq or not seqs:
        return np.nan, 0, len(ref_seq) if ref_seq else 0
    covered = set()
    for seq in seqs:
        s_clean = re.sub(r"[^A-Z]", "", str(seq).upper())
        start = ref_seq.find(s_clean)
        if start != -1:
            covered.update(range(start, start + len(s_clean)))
    return round(100.0 * len(covered) / len(ref_seq), 1), len(covered), len(ref_seq)


def peptide_coords(seq: str, ref_seq: str) -> str:
    if not ref_seq:
        return "-"
    s_clean = re.sub(r"[^A-Z]", "", str(seq).upper())
    idx = ref_seq.find(s_clean)
    return f"{idx + 1}-{idx + len(s_clean)}" if idx != -1 else "unmapped"


def load_fp_no_mbr_r6():
    if not FP_NO_MBR_R6_DIR.exists() or not RUN6_ANNOT_FILE.exists():
        return None, None
    prot, pep = load_fragPipe_proteomic_data(FP_NO_MBR_R6_DIR, RUN6_ANNOT_FILE)
    return prot, pep


# ==========================================
# MAIN EXTRACTOR
# ==========================================
def run_extractor(target_gene: str):
    t_up = target_gene.strip().upper()
    ref_seq = CANONICAL_SEQUENCES.get(t_up, "")
    diag_dir = OUT_DIR / f"{target_gene.lower()}_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    mq_all = get_maxquant_datasets(CACHE_DIR)
    fp_all = get_fragpipe_imms_datasets(CACHE_DIR)
    fp_nm_prot, fp_nm_pep = load_fp_no_mbr_r6()

    run_datasets = {
        ("IP1", "MaxQuant"): mq_all["run4_no_LB"],
        ("IP2", "MaxQuant"): mq_all["run5_no_LB"],
        ("IP3", "MaxQuant"): mq_all["run6_with_LB"],
        ("IP1", "FragPipe_MBR"): fp_all["run4"],
        ("IP2", "FragPipe_MBR"): fp_all["run5"],
        ("IP3", "FragPipe_MBR"): fp_all["run6_with_LB"],
    }
    if fp_nm_prot is not None:
        run_datasets[("IP3", "FragPipe_noMBR")] = {"prot": fp_nm_prot, "pep": fp_nm_pep}

    pep_summary_rows = []
    per_sample_rows = []
    coverage_rows = []

    for (ip_lbl, eng_lbl), d_obj in run_datasets.items():
        prot_df = prep_df(d_obj.get("prot"))
        pep_df = prep_df(d_obj.get("pep"))
        if pep_df.empty or "Peptide Sequence" not in pep_df.columns:
            continue

        qcol = get_quant_col(pep_df)
        pep_df[qcol] = pd.to_numeric(pep_df[qcol], errors="coerce")
        pep_df = pep_df[pep_df[qcol].notna() & (pep_df[qcol] > 0)].copy()
        pep_df["Log2_Int"] = np.log2(pep_df[qcol])

        # Compute experiment-wide & per-cohort background peptide intensity benchmarks
        # (calculated on Liver Lysate reactions separately from LB controls)
        liver_all = pep_df[~pep_df["Is_LB"]]
        gald_all = liver_all[liver_all["Group_Norm"] == "GALD"]

        # Per-peptide average across Liver samples and across GALD samples (for percentile / mean comparison)
        liver_pep_means = liver_all.groupby("Peptide Sequence")["Log2_Int"].mean()
        gald_pep_means = gald_all.groupby("Peptide Sequence")["Log2_Int"].mean()

        run_liver_mean_log2 = float(liver_pep_means.mean()) if not liver_pep_means.empty else np.nan
        run_liver_median_log2 = float(liver_pep_means.median()) if not liver_pep_means.empty else np.nan
        gald_mean_log2 = float(gald_pep_means.mean()) if not gald_pep_means.empty else np.nan
        gald_median_log2 = float(gald_pep_means.median()) if not gald_pep_means.empty else np.nan
        gald_mad = float(np.median(np.abs(gald_pep_means - gald_median_log2))) if not gald_pep_means.empty else np.nan

        # Also pull protein group info from protein table for this run/engine
        prot_hits = match_target_gene(prot_df, target_gene)
        pg_list = sorted(prot_hits["Protein Group"].dropna().astype(str).unique()) if (not prot_hits.empty and "Protein Group" in prot_hits.columns) else []
        pg_str = " | ".join(pg_list) if pg_list else "(Not in protein LFQ table)"

        # Match target gene peptides
        t_pep = match_target_gene(pep_df, target_gene)

        # Sample metadata for ALL samples in this run (including those with 0 SKP1 peptides)
        all_samples_meta = (
            prot_df[["Sample_str", "Group_Norm", "Is_LB", "Cohort_Label"]]
            .drop_duplicates(subset=["Sample_str"])
            .sort_values(["Is_LB", "Group_Norm", "Sample_str"])
        )
        cohort_totals = all_samples_meta.groupby("Cohort_Label")["Sample_str"].nunique().to_dict()

        # Sequence coverage summary (overall & GALD-only)
        all_seqs = sorted(t_pep["Peptide Sequence"].dropna().astype(str).unique()) if not t_pep.empty else []
        gald_seqs = sorted(
            t_pep.loc[(~t_pep["Is_LB"]) & (t_pep["Group_Norm"] == "GALD"), "Peptide Sequence"]
            .dropna().astype(str).unique()
        ) if not t_pep.empty else []
        cov_all, aa_all, ref_len = calc_coverage(all_seqs, ref_seq)
        cov_gald, aa_gald, _ = calc_coverage(gald_seqs, ref_seq)

        coverage_rows.append({
            "Experiment": ip_lbl,
            "Engine": eng_lbl,
            "Protein_Groups_in_ProtTable": pg_str,
            "N_Unique_Peptides_All": len(all_seqs),
            "N_Unique_Peptides_GALD": len(gald_seqs),
            "Covered_AA_All": f"{aa_all}/{ref_len}" if ref_len else "-",
            "Coverage_Pct_All": cov_all,
            "Covered_AA_GALD": f"{aa_gald}/{ref_len}" if ref_len else "-",
            "Coverage_Pct_GALD": cov_gald,
            "Run_Liver_Mean_Pep_Log2": round(run_liver_mean_log2, 3),
            "GALD_Mean_Pep_Log2": round(gald_mean_log2, 3),
        })

        if t_pep.empty:
            continue

        # Score / probability columns
        score_col = next(
            (c for c in ("Score", "Peptide Probability", "Probability", "Best Probability") if c in t_pep.columns and t_pep[c].notna().any()),
            None,
        )
        pep_err_col = "PEP" if ("PEP" in t_pep.columns and t_pep["PEP"].notna().any()) else None

        # Per-peptide detailed summary
        for seq, sdf in t_pep.groupby("Peptide Sequence"):
            seq_s = str(seq).strip()
            liv = sdf[~sdf["Is_LB"]]
            lb = sdf[sdf["Is_LB"]]

            g_sub = liv[liv["Group_Norm"] == "GALD"]
            h_sub = liv[liv["Group_Norm"] == "Healthy donor"]
            sp_sub = liv[liv["Group_Norm"] == "GALD_spouse"]
            ctrl_sub = liv[liv["Group_Norm"] != "GALD"]

            g_mean = float(g_sub["Log2_Int"].mean()) if not g_sub.empty else np.nan
            ctrl_mean = float(ctrl_sub["Log2_Int"].mean()) if not ctrl_sub.empty else np.nan
            all_liv_mean = float(liv["Log2_Int"].mean()) if not liv.empty else np.nan

            # Percentile & Robust Z within GALD peptide distribution
            if pd.notna(g_mean) and not gald_pep_means.empty:
                g_pct = round(100.0 * float((gald_pep_means <= g_mean).mean()), 1)
                g_rz = round((g_mean - gald_median_log2) / (1.4826 * gald_mad), 2) if (gald_mad and gald_mad > 0) else np.nan
                above_gald_mean = bool(g_mean > gald_mean_log2)
            else:
                g_pct, g_rz, above_gald_mean = np.nan, np.nan, False

            above_run_mean = bool(all_liv_mean > run_liver_mean_log2) if pd.notna(all_liv_mean) else False

            pep_summary_rows.append({
                "Experiment": ip_lbl,
                "Engine": eng_lbl,
                "Peptide_Sequence": seq_s,
                "Coords_P63208": peptide_coords(seq_s, ref_seq),
                "Length": len(seq_s),
                "Protein_Group": str(sdf["Protein Group"].iloc[0]) if "Protein Group" in sdf.columns else "",
                "GALD_Det": f"{g_sub['Sample_str'].nunique()}/{cohort_totals.get('GALD', 0)}",
                "Healthy_Det": f"{h_sub['Sample_str'].nunique()}/{cohort_totals.get('Healthy donor', 0)}" if "Healthy donor" in cohort_totals else "-",
                "Spouse_Det": f"{sp_sub['Sample_str'].nunique()}/{cohort_totals.get('GALD_spouse', 0)}" if "GALD_spouse" in cohort_totals else "-",
                "LB_Det": f"{lb['Sample_str'].nunique()}/{sum(v for k, v in cohort_totals.items() if '(LB)' in k)}" if any("(LB)" in k for k in cohort_totals) else "-",
                "Score_or_Prob": round(float(pd.to_numeric(sdf[score_col], errors="coerce").max()), 4) if score_col else np.nan,
                "Min_PEP": float(pd.to_numeric(sdf[pep_err_col], errors="coerce").min()) if pep_err_col else np.nan,
                "GALD_Mean_Log2": round(g_mean, 3) if pd.notna(g_mean) else np.nan,
                "Ctrl_Mean_Log2": round(ctrl_mean, 3) if pd.notna(ctrl_mean) else np.nan,
                "GALD_vs_Ctrl_Log2Diff": round(g_mean - ctrl_mean, 3) if (pd.notna(g_mean) and pd.notna(ctrl_mean)) else np.nan,
                "GALD_AllPep_Mean_Log2": round(gald_mean_log2, 3),
                "Above_GALD_Mean_LFQ": above_gald_mean,
                "Above_Run_Mean_LFQ": above_run_mean,
                "GALD_Pep_Pct": g_pct,
                "GALD_Pep_RobustZ": g_rz,
            })

        # Per-sample SKP1 peptide count & sequences
        sample_to_seqs = t_pep.groupby("Sample_str")["Peptide Sequence"].apply(lambda x: sorted(set(x.astype(str)))).to_dict()
        sample_to_mean_int = t_pep.groupby("Sample_str")["Log2_Int"].mean().to_dict()
        sample_bg_mean = pep_df.groupby("Sample_str")["Log2_Int"].mean().to_dict()

        for _, mr in all_samples_meta.iterrows():
            s = mr["Sample_str"]
            seqs = sample_to_seqs.get(s, [])
            s_int = sample_to_mean_int.get(s, np.nan)
            bg_int = sample_bg_mean.get(s, np.nan)
            per_sample_rows.append({
                "Experiment": ip_lbl,
                "Engine": eng_lbl,
                "Sample": s,
                "Cohort": mr["Cohort_Label"],
                "N_SKP1_Peptides": len(seqs),
                "Mean_SKP1_Pep_Log2": round(float(s_int), 3) if pd.notna(s_int) else np.nan,
                "Sample_AllPep_Mean_Log2": round(float(bg_int), 3) if pd.notna(bg_int) else np.nan,
                "Above_Sample_Mean_LFQ": bool(s_int > bg_int) if (pd.notna(s_int) and pd.notna(bg_int)) else False,
                "Detected_Sequences": "; ".join(seqs) if seqs else "-",
            })

    cov_df = pd.DataFrame(coverage_rows)
    pep_df_out = pd.DataFrame(pep_summary_rows)
    samp_df_out = pd.DataFrame(per_sample_rows)

    cov_df.to_csv(diag_dir / f"{target_gene}_Coverage_and_ProteinGroups.tsv", sep="\t", index=False)
    pep_df_out.to_csv(diag_dir / f"{target_gene}_Peptide_Enrichment_Summary.tsv", sep="\t", index=False)
    samp_df_out.to_csv(diag_dir / f"{target_gene}_PerSample_Peptide_Counts.tsv", sep="\t", index=False)

    print("=" * 95)
    print(f"PROTEIN GROUPS & SEQUENCE COVERAGE FOR {target_gene} (Canonical P63208 = {len(ref_seq)} aa)")
    print("=" * 95)
    print(cov_df.to_string(index=False))

    print("\n" + "=" * 95)
    print(f"PEPTIDE-LEVEL DETECTIONS, SCORES & INTENSITY VS. MEAN LFQ FOR {target_gene}")
    print("=" * 95)
    if not pep_df_out.empty:
        print(pep_df_out.to_string(index=False))
    else:
        print("No peptides found.")

    print("\n" + "=" * 95)
    print(f"PER-SAMPLE PEPTIDE COUNT DISTRIBUTION (samples with >=1 {target_gene} peptide)")
    print("=" * 95)
    if not samp_df_out.empty:
        pos = samp_df_out[samp_df_out["N_SKP1_Peptides"] > 0]
        summary_by_cohort = (
            samp_df_out.groupby(["Experiment", "Engine", "Cohort"])
            .agg(
                Total_Samples=("Sample", "count"),
                Samples_With_Peps=("N_SKP1_Peptides", lambda s: int((s > 0).sum())),
                Samples_Above_SampleMean=("Above_Sample_Mean_LFQ", "sum"),
                Min_Peps_Pos=("N_SKP1_Peptides", lambda s: int(s[s > 0].min()) if (s > 0).any() else 0),
                Median_Peps_Pos=("N_SKP1_Peptides", lambda s: float(s[s > 0].median()) if (s > 0).any() else 0.0),
                Max_Peps_Pos=("N_SKP1_Peptides", "max"),
            )
            .reset_index()
        )
        print(summary_by_cohort.to_string(index=False))
        print(f"\n✅ Full per-sample table saved to: {diag_dir / f'{target_gene}_PerSample_Peptide_Counts.tsv'}")
        print(f"✅ Full peptide enrichment table saved to: {diag_dir / f'{target_gene}_Peptide_Enrichment_Summary.tsv'}")
        print(f"✅ Coverage & protein groups saved to: {diag_dir / f'{target_gene}_Coverage_and_ProteinGroups.tsv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract detailed peptide-level SKP1 metrics and intensity vs. mean LFQ.")
    parser.add_argument("--gene", type=str, default="SKP1", help="Target gene symbol (default: SKP1)")
    args = parser.parse_args()
    run_extractor(args.gene)