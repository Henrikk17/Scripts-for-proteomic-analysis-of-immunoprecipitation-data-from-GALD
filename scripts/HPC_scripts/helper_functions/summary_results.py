import pickle
from pathlib import Path

try:
    from helper_functions.feature_id_utils import resolve_feature_gene_ids
except ImportError:
    from feature_id_utils import resolve_feature_gene_ids

cache = Path("../cache_master_pipeline")
fp = pickle.load(open(cache / "fp_imms_master_data.pkl", "rb"))
mq = pickle.load(open(cache / "mq_master_data.pkl", "rb"))

pairs = [
    ("IP1 (R4)", mq["run4_no_LB"], fp["run4"]),
    ("IP2 (R5)", mq["run5_no_LB"], fp["run5"]),
    ("IP3 (R6, Liver only)", mq["run6_no_LB"], fp["run6_no_LB"]),
    ("IP3 (R6, Liver + LB)", mq["run6_with_LB"], fp["run6_with_LB"]),
]


for label, d_mq, d_fp in pairs:
    print(f"=== {label} ===")
    for eng, d in [("MaxQuant", d_mq), ("FragPipe", d_fp)]:
        prot_df = d.get("prot")
        pep_df = d.get("pep")

        pg_col = "Protein Group" if (prot_df is not None and "Protein Group" in prot_df.columns) else "Protein"
        has_prot = prot_df is not None and not prot_df.empty
        n_pg_all = prot_df[pg_col].nunique() if (has_prot and pg_col in prot_df.columns) else 0
        per_samp_pg = (
            prot_df.groupby("Sample")[pg_col].nunique()
            if (has_prot and pg_col in prot_df.columns)
            else None
        )

        resolved_df = resolve_feature_gene_ids(prot_df, inplace=False) if has_prot else None
        feat_df = resolved_df.dropna(subset=["Gene"]) if resolved_df is not None else None
        has_src = resolved_df is not None and "Gene_Source" in resolved_df.columns
        gene_df = resolved_df[resolved_df["Gene_Source"] == "Gene"] if has_src else feat_df
        fb_df = resolved_df[resolved_df["Gene_Source"] == "Protein_ID"] if has_src else None

        n_features = feat_df["Gene"].nunique() if feat_df is not None else 0
        n_annotated_genes = gene_df["Gene"].nunique() if gene_df is not None else 0
        n_fallback_ids = fb_df["Gene"].nunique() if fb_df is not None else 0
        n_pg_with_gene = gene_df[pg_col].nunique() if (gene_df is not None and pg_col in gene_df.columns) else 0
        n_pg_fallback = fb_df[pg_col].nunique() if (fb_df is not None and pg_col in fb_df.columns) else 0
        per_samp_features = feat_df.groupby("Sample")["Gene"].nunique() if feat_df is not None else None

        if pep_df is not None and not pep_df.empty and "Peptide Sequence" in pep_df.columns:
            pep_clean = pep_df["Peptide Sequence"].dropna().astype(str).str.strip()
            pep_clean = pep_clean[pep_clean.ne("") & ~pep_clean.str.lower().isin({"nan", "none", "na"})]
            n_peps = pep_clean.nunique()
            n_pep_det = len(pep_df)
            per_samp_peps = (
                pep_df.assign(_pep=pep_df["Peptide Sequence"].astype(str).str.strip())
                .groupby("Sample")["_pep"]
                .nunique()
            )
            pep_summary = (
                f"{n_peps:,} unique peptides ({n_pep_det:,} pep detections, "
                f"median {per_samp_peps.median():.0f} peps/sample)"
            )
        else:
            pep_summary = "no peptide data"

        med_pg = f"{per_samp_pg.median():.0f}" if (per_samp_pg is not None and not per_samp_pg.empty) else "0"
        med_feat = f"{per_samp_features.median():.0f}" if (per_samp_features is not None and not per_samp_features.empty) else "0"
        n_prot_det = len(prot_df) if has_prot else 0
        n_samples = prot_df["Sample"].nunique() if (has_prot and "Sample" in prot_df.columns) else 0

        print(
            f"  {eng:8s}: {n_pg_all:,} unique PGs ({n_pg_with_gene:,} w/ gene, {n_pg_fallback:,} w/ Protein_ID fallback) | "
            f"{n_features:,} unique features ({n_annotated_genes:,} genes + {n_fallback_ids:,} fallback Protein_IDs) | "
            f"{n_prot_det:,} prot detections "
            f"(median {med_pg} PG / {med_feat} features/sample) | "
            f"{pep_summary} (n={n_samples} samples)"
        )