import pickle
from pathlib import Path

cache = Path("../cache_master_pipeline")
fp = pickle.load(open(cache / "fp_imms_master_data.pkl", "rb"))
mq = pickle.load(open(cache / "mq_master_data.pkl", "rb"))

pairs = [
    ("IP1 (R4)", mq["run4_no_LB"], fp["run4"]),
    ("IP2 (R5)", mq["run5_no_LB"], fp["run5"]),
    ("IP3 (R6, Liver only)", mq["run6_no_LB"], fp["run6_no_LB"]),
    ("IP3 (R6, Liver + LB)", mq["run6_with_LB"], fp["run6_with_LB"]),
]


def _clean_genes(df):
    g = df["Gene"].astype(str).str.split(";").str[0].str.strip()
    return df[df["Gene"].notna() & ~g.str.lower().isin({"", "nan", "none", "na"})].assign(Gene_clean=g)


for label, d_mq, d_fp in pairs:
    print(f"=== {label} ===")
    for eng, d in [("MaxQuant", d_mq), ("FragPipe", d_fp)]:
        prot_df = d.get("prot")
        pep_df = d.get("pep")

        pg_col = "Protein Group" if (prot_df is not None and "Protein Group" in prot_df.columns) else "Protein"
        n_pg_all = prot_df[pg_col].nunique() if (prot_df is not None and pg_col in prot_df.columns) else 0
        per_samp_pg = (
            prot_df.groupby("Sample")[pg_col].nunique()
            if (prot_df is not None and not prot_df.empty and pg_col in prot_df.columns)
            else None
        )

        g_df = _clean_genes(prot_df) if (prot_df is not None and not prot_df.empty) else None
        n_genes = g_df["Gene_clean"].nunique() if g_df is not None else 0
        n_pg_with_gene = g_df[pg_col].nunique() if (g_df is not None and pg_col in g_df.columns) else 0
        per_samp_genes = g_df.groupby("Sample")["Gene_clean"].nunique() if g_df is not None else None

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

        print(
            f"  {eng:8s}: {n_pg_all:,} unique PGs ({n_pg_with_gene:,} w/ gene) | "
            f"{n_genes:,} unique genes | "
            f"{len(prot_df):,} prot detections "
            f"(median {per_samp_pg.median():.0f} PG / {per_samp_genes.median():.0f} genes/sample) | "
            f"{pep_summary} (n={prot_df['Sample'].nunique()} samples)"
        )