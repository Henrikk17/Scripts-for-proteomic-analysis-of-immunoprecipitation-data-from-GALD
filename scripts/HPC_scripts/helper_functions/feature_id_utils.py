"""Shared utilities for normalizing leading gene symbols and UniProt protein IDs."""

import re
import numpy as np
import pandas as pd

_MISSING_TOKENS = {"", "nan", "none", "na", "null"}

# Match canonical 6- or 10-character UniProt accessions with an isoform suffix (e.g. P01857-2, A0A0B4J1V0-3)
_UNIPROT_ISOFORM_RE = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})-\d+$",
    flags=re.IGNORECASE,
)


def extract_leading_gene(val):
    """Return the leading non-empty gene symbol from a semicolon-delimited string, else np.nan."""
    if val is None or pd.isna(val):
        return np.nan

    for part in str(val).split(";"):
        tok = part.strip()
        if tok.lower() not in _MISSING_TOKENS:
            return tok

    return np.nan


def extract_leading_protein_id(val, strip_isoform=True):
    """
    Return the normalized leading protein accession from MaxQuant or FragPipe IDs.

    Handles semicolon-delimited protein lists, pipe-delimited UniProt headers
    (e.g., 'sp|P01857|IGHG1_HUMAN' or 'tr|A0A0B4J1V0-2|...'), FASTA descriptions,
    and optional stripping of UniProt isoform suffixes (e.g., '-2').
    """
    if val is None or pd.isna(val):
        return np.nan

    for part in str(val).split(";"):
        tok = part.strip()
        if tok.lower() in _MISSING_TOKENS:
            continue

        if "|" in tok:
            pipe_parts = [p.strip() for p in tok.split("|")]
            if len(pipe_parts) >= 2 and pipe_parts[1] and pipe_parts[1].lower() not in _MISSING_TOKENS:
                tok = pipe_parts[1]
            else:
                valid_parts = [
                    p for p in pipe_parts
                    if p and p.lower() not in _MISSING_TOKENS and p.lower() not in {"sp", "tr"}
                ]
                if not valid_parts:
                    continue
                tok = valid_parts[0]

        ws_parts = tok.split()
        if not ws_parts:
            continue
        tok = ws_parts[0].strip()
        if tok.lower() in _MISSING_TOKENS:
            continue

        if strip_isoform:
            iso_match = _UNIPROT_ISOFORM_RE.match(tok)
            if iso_match:
                tok = iso_match.group(1).upper()

        return tok

    return np.nan


def normalize_leading_genes(series):
    """Vectorized-style extraction of leading gene symbols via unique-value mapping."""
    if series.empty:
        return pd.Series(index=series.index, dtype="object")

    unique_vals = series.dropna().unique()
    mapping = {val: extract_leading_gene(val) for val in unique_vals}
    return series.map(mapping).astype("object")


def normalize_leading_protein_ids(series, strip_isoform=True):
    """Vectorized-style extraction of normalized leading protein IDs via unique-value mapping."""
    if series.empty:
        return pd.Series(index=series.index, dtype="object")

    unique_vals = series.dropna().unique()
    mapping = {val: extract_leading_protein_id(val, strip_isoform=strip_isoform) for val in unique_vals}
    return series.map(mapping).astype("object")


def resolve_feature_gene_ids(
    df,
    gene_col="Gene",
    protein_cols=("Protein", "Protein Group"),
    strip_isoform=True,
    inplace=False,
):
    """
    Normalize leading gene symbols and fall back to the normalized leading protein ID
    whenever the gene symbol is missing or empty.

    Preserves 'Gene_Annotated' and 'Gene_Source' on first resolution, always updates
    'Protein_short' and 'Gene', and never overwrites raw 'Protein' or 'Protein Group'.
    """
    if df is None or df.empty:
        return df if (df is None or inplace) else df.copy()

    out = df if inplace else df.copy()

    fallback_id = pd.Series(np.nan, index=out.index, dtype="object")
    for col in protein_cols:
        if col in out.columns:
            cand = normalize_leading_protein_ids(out[col], strip_isoform=strip_isoform)
            fallback_id = fallback_id.where(fallback_id.notna(), cand)

    if gene_col in out.columns:
        clean_gene = normalize_leading_genes(out[gene_col])
    else:
        clean_gene = pd.Series(np.nan, index=out.index, dtype="object")

    if "Gene_Source" not in out.columns:
        out["Gene_Annotated"] = clean_gene
        out["Gene_Source"] = np.where(
            clean_gene.notna(),
            "Gene",
            np.where(fallback_id.notna(), "Protein_ID", "Missing"),
        )

    out["Protein_short"] = fallback_id
    out[gene_col] = clean_gene.where(clean_gene.notna(), fallback_id)
    return out
