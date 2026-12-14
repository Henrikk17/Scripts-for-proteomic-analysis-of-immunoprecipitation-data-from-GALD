"""
Fill summary table of GALD-enriched proteins (Volcano / limma vs. Fisher's Exact Test)
across all four pairwise comparisons directly from the exported per-engine output files:
  - MaxQuant_Enriched_Proteins.txt
  - FragPipe_IMMS_Enriched_Proteins.txt
"""

from pathlib import Path
import pandas as pd

OUT_DIR = Path("../plots/mq_vs_fragpipe_comparison")
MQ_FILE = OUT_DIR / "MaxQuant_Enriched_Proteins.txt"
FP_FILE = OUT_DIR / "FragPipe_IMMS_Enriched_Proteins.txt"

SUBSET_ORDER = [
    ("R4_GALD_vs_Healthy", "IP1"),
    ("R5_GALD_vs_Spouse", "IP2"),
    ("R6_GALD_vs_Healthy", "IP3 (GALD mothers vs. normal mothers)"),
    ("R6_GALD_vs_Spouse", "IP3 (GALD mothers vs. spouses)"),
]


def summarize_enriched_table(tsv_path: Path, engine_label: str) -> pd.DataFrame:
    df = pd.read_csv(tsv_path, sep="\t")

    rows = []
    for subset_key, row_label in SUBSET_ORDER:
        sub_df = df[df["Subset"] == subset_key]

        volc_genes = sorted(sub_df.loc[sub_df["Analysis"] == "Volcano", "Gene"].dropna().unique())
        fish_genes = sorted(sub_df.loc[sub_df["Analysis"] == "Fisher", "Gene"].dropna().unique())
        overlap_genes = sorted(set(volc_genes) & set(fish_genes))

        rows.append({
            "Comparison": row_label,
            "Protein abundance (limma) — Count": len(volc_genes),
            "Protein abundance (limma) — GALD enriched": ", ".join(volc_genes) if volc_genes else "-",
            "Protein presence/absence (Fisher) — Count": len(fish_genes),
            "Protein presence/absence (Fisher) — GALD enriched": ", ".join(fish_genes) if fish_genes else "-",
            "Both (limma ∩ Fisher) — Count": len(overlap_genes),
            "Both (limma ∩ Fisher) — Genes": ", ".join(overlap_genes) if overlap_genes else "-",
        })

    table_df = pd.DataFrame(rows)
    print(f"\n=== {engine_label} ({tsv_path.name}) ===")
    print(table_df.to_string(index=False))
    return table_df


if __name__ == "__main__":
    mq_tbl = summarize_enriched_table(MQ_FILE, "MaxQuant")
    fp_tbl = summarize_enriched_table(FP_FILE, "FragPipe (IM-MS)")

    mq_tbl.to_csv(OUT_DIR / "Summary_Enriched_Table_MaxQuant.tsv", sep="\t", index=False)
    fp_tbl.to_csv(OUT_DIR / "Summary_Enriched_Table_FragPipe.tsv", sep="\t", index=False)

    # Combined side-by-side count + cross-engine overlap summary
    combined_rows = []
    for (_, label), (_, r_mq), (_, r_fp) in zip(SUBSET_ORDER, mq_tbl.iterrows(), fp_tbl.iterrows()):
        mq_v = set(r_mq["Protein abundance (limma) — GALD enriched"].split(", ")) - {"-"}
        fp_v = set(r_fp["Protein abundance (limma) — GALD enriched"].split(", ")) - {"-"}
        mq_f = set(r_mq["Protein presence/absence (Fisher) — GALD enriched"].split(", ")) - {"-"}
        fp_f = set(r_fp["Protein presence/absence (Fisher) — GALD enriched"].split(", ")) - {"-"}

        combined_rows.append({
            "Comparison": label,
            "limma (MQ | FP | Both)": f"{len(mq_v)} | {len(fp_v)} | {len(mq_v & fp_v)}",
            "limma Both Genes": ", ".join(sorted(mq_v & fp_v)) or "-",
            "Fisher (MQ | FP | Both)": f"{len(mq_f)} | {len(fp_f)} | {len(mq_f & fp_f)}",
            "Fisher Both Genes": ", ".join(sorted(mq_f & fp_f)) or "-",
        })

    comb_df = pd.DataFrame(combined_rows)
    print("\n=== Cross-Engine Summary (MaxQuant | FragPipe | Intersection) ===")
    print(comb_df.to_string(index=False))
    comb_df.to_csv(OUT_DIR / "Summary_Enriched_Table_CrossEngine.tsv", sep="\t", index=False)