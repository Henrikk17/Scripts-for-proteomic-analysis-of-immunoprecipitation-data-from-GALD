import pickle
from pathlib import Path

cache = Path("../cache_master_pipeline")
fp = pickle.load(open(cache / "fp_imms_master_data.pkl", "rb"))
mq = pickle.load(open(cache / "mq_master_data.pkl", "rb"))

pairs = [
    ("IP1 (R4)", mq["run4_no_LB"]["prot"], fp["run4"]["prot"]),
    ("IP2 (R5)", mq["run5_no_LB"]["prot"], fp["run5"]["prot"]),
    ("IP3 (R6, Liver only)", mq["run6_no_LB"]["prot"], fp["run6_no_LB"]["prot"]),
    ("IP3 (R6, Liver + LB)", mq["run6_with_LB"]["prot"], fp["run6_with_LB"]["prot"]),
]

for label, d_mq, d_fp in pairs:
    print(f"=== {label} ===")
    for eng, df in [("MaxQuant", d_mq), ("FragPipe", d_fp)]:
        clean = df.dropna(subset=["Gene"]).copy()
        clean["Gene"] = clean["Gene"].astype(str).str.split(";").str[0].str.strip()
        clean = clean[clean["Gene"].ne("") & clean["Gene"].str.lower().ne("nan")]
        per_samp = clean.groupby("Sample")["Gene"].nunique()
        print(
            f"  {eng:8s}: {clean['Gene'].nunique():,} unique genes | "
            f"{len(clean):,} total detections | "
            f"median {per_samp.median():.0f} (range {per_samp.min()}–{per_samp.max()}) per sample "
            f"(n={clean['Sample'].nunique()} samples)"
        )
