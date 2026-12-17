# 25/05-2026 (Updated: preserve Subject_ID from annotation table; LFQ-only)

# Function for loading FragPipe output data (MaxQuant-Compatible & Auto-Extracting Sample IDs):

import pandas as pd
import numpy as np
import warnings
from pathlib import Path

try:
    from helper_functions.feature_id_utils import resolve_feature_gene_ids
except ImportError:
    from feature_id_utils import resolve_feature_gene_ids


def _filter_contaminants_and_decoys(df, contam_pattern=r'contam|con__|^rev_'):
    """Filter contaminants and always exclude rev_ decoys from a FragPipe table."""
    has_contam_col = 'Is Contaminant' in df.columns
    if has_contam_col:
        is_contam = (
            df['Is Contaminant']
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(['true', '1', 'yes'])
        )
        df = df[~is_contam].copy()

    if 'Protein' in df.columns:
        pattern = r'^rev_' if has_contam_col else contam_pattern
        df = df[
            ~df['Protein'].astype(str).str.contains(pattern, case=False, regex=True, na=False)
        ].copy()

    return df


def _extract_subject_map(annot_df, annot_label):
    """Detect and standardize a subject/donor ID column from the annotation table."""
    col_lookup = {c.strip().lower(): c for c in annot_df.columns}
    candidates = ['subject_id', 'donor_id', 'pair_id', 'subject', 'donor', 'patient_id', 'individual']
    matched_col = next((col_lookup[k] for k in candidates if k in col_lookup), None)

    if matched_col is None:
        print(
            f"⚠️ Warning: No Subject_ID/Donor_ID column found in {annot_label} "
            f"(columns: {list(annot_df.columns)}). Background pairing will fall back to sample-number offset."
        )
        return None

    raw_subj = annot_df[matched_col].astype(str).str.strip()
    cleaned_subj = raw_subj.where(~raw_subj.str.lower().isin({'', 'nan', 'none', 'na'}))

    sample_to_subject = dict(zip(annot_df['sample'].astype(str).str.strip(), cleaned_subj))
    n_valid = int(cleaned_subj.notna().sum())
    print(f"Mapped Subject_ID from annotation column '{matched_col}' ({n_valid}/{len(annot_df)} samples annotated).")
    return sample_to_subject


def load_fragPipe_proteomic_data(ROOT, annotation_file):
    """
    Loads and processes proteomic files from the specified FragPipe root path.
    Standardizes column names to match MaxQuant outputs, extracts clean sample IDs,
    and preserves Subject_ID from the annotation table.
    """
    print("--- Loading FragPipe proteomic output data ---")

    # ==========================================
    # 1. LOAD ANNOTATIONS
    # ==========================================
    annot_path = Path(annotation_file)
    annot_df = pd.read_csv(annot_path, sep='\t')
    for col in ['sample', 'condition', 'sample_type']:
        if col in annot_df.columns:
            annot_df[col] = annot_df[col].astype(str).str.strip()

    sample_to_group = dict(zip(annot_df['sample'], annot_df['condition']))
    sample_to_type = dict(zip(annot_df['sample'], annot_df['sample_type']))
    sample_to_subject = _extract_subject_map(annot_df, annot_path.name)

    print(f"Loaded annotations: Found {len(sample_to_group)} total samples in annotation file.")

    root_path = Path(ROOT)
    prot_file = root_path / "combined_protein.tsv"
    pep_file = root_path / "combined_peptide.tsv"

    contam_pattern = r'contam|con__|^rev_'

    # ==========================================
    # 2. LOAD & MELT PROTEIN DATA
    # ==========================================
    print("\nProcessing combined_protein.tsv...")
    with warnings.catch_warnings():
        warnings.simplefilter(action='ignore', category=pd.errors.DtypeWarning)
        prot_df = pd.read_csv(prot_file, sep='\t')

    # --- Contaminant & Decoy Filtering ---
    prot_df = _filter_contaminants_and_decoys(prot_df, contam_pattern=contam_pattern)

    # --- Rename & Standardize Columns to Match MaxQuant ---
    if 'Description' in prot_df.columns and 'Protein Description' not in prot_df.columns:
        prot_df.rename(columns={'Description': 'Protein Description'}, inplace=True)

    if 'Protein Group' not in prot_df.columns:
        prot_df['Protein Group'] = prot_df['Protein']

    if 'Protein Name' not in prot_df.columns:
        prot_df['Protein Name'] = prot_df['Protein']

    # --- Dynamically grab FragPipe LFQ Columns ---
    lfq_cols_prot = [c for c in prot_df.columns if c.endswith('MaxLFQ Intensity')]
    suffix_prot = ' MaxLFQ Intensity'

    if not lfq_cols_prot:
        lfq_cols_prot = [c for c in prot_df.columns if c.endswith('Razor Intensity')]
        suffix_prot = ' Razor Intensity'

    if not lfq_cols_prot:
        lfq_cols_prot = [c for c in prot_df.columns if c.endswith('Intensity') and not c.endswith('MaxLFQ Intensity')]
        suffix_prot = ' Intensity'

    prot_id_vars_target = [
        'Protein', 'Protein Group', 'Gene', 'Protein Description',
        'Protein Name', 'Protein Probability', 'Combined Total Peptides'
    ]
    prot_id_vars = [col for col in prot_id_vars_target if col in prot_df.columns]

    # Melt into long format
    melted_prot = prot_df.melt(
        id_vars=prot_id_vars,
        value_vars=lfq_cols_prot,
        var_name='Sample_Col',
        value_name='Razor Intensity'
    )

    # --- Clean & Extract Sample IDs ---
    raw_sample_names_prot = melted_prot['Sample_Col'].str.replace(suffix_prot, '', regex=False).str.strip()
    extracted_ids_prot = raw_sample_names_prot.str.extract(r'(?i)_s(\d+)', expand=False)

    if extracted_ids_prot.isna().any():
        failed_raw = raw_sample_names_prot[extracted_ids_prot.isna()].unique()
        raise ValueError(f"❌ Regex extraction failed! Could not find '_s##' in these protein files:\n{failed_raw}")

    melted_prot['Sample'] = 'sample_' + extracted_ids_prot.astype(int).astype(str)
    melted_prot['Group'] = melted_prot['Sample'].map(sample_to_group)
    melted_prot['Sample_type'] = melted_prot['Sample'].map(sample_to_type)
    melted_prot['Subject_ID'] = (
        melted_prot['Sample'].map(sample_to_subject)
        if sample_to_subject is not None else np.nan
    )

    # --- SANITY CHECK ---
    unique_mapped_samples_prot = melted_prot['Sample'].unique()
    unique_annot_samples = annot_df['sample'].unique()
    missing_from_annot = set(unique_mapped_samples_prot) - set(unique_annot_samples)

    if len(missing_from_annot) > 0:
        raise ValueError(f"❌ Mapping Error in combined_protein.tsv! Missing annotations for extracted IDs: {missing_from_annot}")

    # Drop zeroes and NaNs
    master_prot_df = melted_prot[(melted_prot['Razor Intensity'].notna()) &
                                 (melted_prot['Razor Intensity'] > 0)].copy()

    resolve_feature_gene_ids(master_prot_df, inplace=True)
    n_fb_prot = int((master_prot_df['Gene_Source'] == 'Protein_ID').sum()) if 'Gene_Source' in master_prot_df.columns else 0
    n_fb_ids = int(master_prot_df.loc[master_prot_df['Gene_Source'] == 'Protein_ID', 'Gene'].nunique()) if n_fb_prot > 0 else 0

    print(f"-> Loaded {len(master_prot_df)} positive LFQ protein detections ({n_fb_prot} detections across {n_fb_ids} unique IDs using leading Protein_ID fallback).")

    # ==========================================
    # 3. LOAD & MELT PEPTIDE DATA
    # ==========================================
    print("\nProcessing combined_peptide.tsv...")
    with warnings.catch_warnings():
        warnings.simplefilter(action='ignore', category=pd.errors.DtypeWarning)
        pep_df = pd.read_csv(pep_file, sep='\t')

    pep_df = _filter_contaminants_and_decoys(pep_df, contam_pattern=contam_pattern)

    if 'Peptide' in pep_df.columns:
        pep_df.rename(columns={'Peptide': 'Peptide Sequence'}, inplace=True)
    elif 'Sequence' in pep_df.columns and 'Peptide Sequence' not in pep_df.columns:
        pep_df.rename(columns={'Sequence': 'Peptide Sequence'}, inplace=True)

    if 'Protein Group' not in pep_df.columns:
        pep_df['Protein Group'] = pep_df['Protein']

    if 'Protein Name' not in pep_df.columns:
        pep_df['Protein Name'] = pep_df['Protein']

    lfq_cols_pep = [c for c in pep_df.columns if c.endswith('MaxLFQ Intensity')]
    suffix_pep = ' MaxLFQ Intensity'

    if not lfq_cols_pep:
        lfq_cols_pep = [c for c in pep_df.columns if c.endswith('Razor Intensity')]
        suffix_pep = ' Razor Intensity'

    if not lfq_cols_pep:
        lfq_cols_pep = [c for c in pep_df.columns if c.endswith('Intensity')]
        suffix_pep = ' Intensity'

    pep_id_vars_target = ['Peptide Sequence', 'Protein', 'Protein Group', 'Gene', 'Protein Name', 'Peptide Probability']
    pep_id_vars = [col for col in pep_id_vars_target if col in pep_df.columns]

    melted_pep = pep_df.melt(
        id_vars=pep_id_vars,
        value_vars=lfq_cols_pep,
        var_name='Sample_Col',
        value_name='Razor Intensity'
    )

    raw_sample_names_pep = melted_pep['Sample_Col'].str.replace(suffix_pep, '', regex=False).str.strip()
    extracted_ids_pep = raw_sample_names_pep.str.extract(r'(?i)_s(\d+)', expand=False)

    if extracted_ids_pep.isna().any():
        failed_raw = raw_sample_names_pep[extracted_ids_pep.isna()].unique()
        raise ValueError(f"❌ Regex extraction failed! Could not find '_s##' in these peptide files:\n{failed_raw}")

    melted_pep['Sample'] = 'sample_' + extracted_ids_pep.astype(int).astype(str)
    melted_pep['Group'] = melted_pep['Sample'].map(sample_to_group)
    melted_pep['Sample_type'] = melted_pep['Sample'].map(sample_to_type)
    melted_pep['Subject_ID'] = (
        melted_pep['Sample'].map(sample_to_subject)
        if sample_to_subject is not None else np.nan
    )

    unique_mapped_samples_pep = melted_pep['Sample'].unique()
    missing_from_annot_pep = set(unique_mapped_samples_pep) - set(unique_annot_samples)

    if len(missing_from_annot_pep) > 0:
        raise ValueError(f"❌ Mapping Error in combined_peptide.tsv! Missing annotations for extracted IDs: {missing_from_annot_pep}")

    master_pep_df = melted_pep[(melted_pep['Razor Intensity'].notna()) &
                               (melted_pep['Razor Intensity'] > 0)].copy()

    desc_mapping = dict(zip(prot_df['Protein'], prot_df['Protein Description']))
    master_pep_df['Protein Description'] = master_pep_df['Protein'].map(desc_mapping)

    resolve_feature_gene_ids(master_pep_df, inplace=True)

    print(f"-> Loaded {len(master_pep_df)} positive peptide detections.")
    print("\n✅ Data loading complete! FragPipe 'master_prot_df' and 'master_pep_df' are ready and structurally match MaxQuant output.")

    return master_prot_df, master_pep_df