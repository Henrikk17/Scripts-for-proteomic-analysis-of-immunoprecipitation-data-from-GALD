#!/usr/bin/env python3
"""
Clinician-Focused Peptide-to-Protein Validation Script for SKP1 (or any --gene).

Reads raw, unfiltered MaxQuant (MBR ON), FragPipe (MBR ON), and FragPipe
(no-MBR) tables first (proteinGroups.txt, peptides.txt, evidence.txt, msms.txt,
combined_protein.tsv, combined_peptide.tsv, combined_ion.tsv, and per-sample
psm.tsv), falling back to cached .pkl tables only when raw directories are
unavailable.

Prints and saves a short, plain-English clinical summary with exact
deduplicated sample counts (excluding sample_14 / sample_56), protein-level
detection and coverage, cohort presence across LFQ vs. raw intensity vs. direct
MS/MS, and mapped peptide identification certainty scores (MaxQuant PEP,
FragPipe PeptideProphet probability and expectation value).

Default outputs (written to <out-dir>/<gene>_diagnostics/):
  <GENE>_Clinical_Summary.md
  <GENE>_Peptide_Evidence.{pdf,png}              (unless --no-plots)
  <GENE>_Per_Sample_Peptide_Matrix.md
  <GENE>_Per_Sample_Peptide_Scores.tsv
  <GENE>_Per_Sample_Peptide_Matrix.pdf           (unless --no-plots)
  <GENE>_Per_Sample_Peptide_Matrix_<EXP>.png     (unless --no-plots)

Optional verbose outputs (enabled with --full-tsv):
  <GENE>_01_protein_groups_and_scores.tsv ... <GENE>_08_scorecard_verdict.tsv
  <GENE>_Forensic_Report.md

Core parsing, exact statistics, and summary formatting use Python stdlib only.

Usage:
    python scripts/HPC_scripts/inspect_skp1.py
    python scripts/HPC_scripts/inspect_skp1.py --gene SKP1 --skip-psm-scan
    python scripts/HPC_scripts/inspect_skp1.py --gene SKP1 --full-tsv
    python scripts/HPC_scripts/inspect_skp1.py --gene CP --accessions P00450 --fasta human.fasta
"""

from __future__ import annotations

import argparse
import csv
import math
import pickle
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Raise CSV field limit safely for very wide semicolon-delimited protein tables
_csv_limit = sys.maxsize
while True:
    try:
        csv.field_size_limit(_csv_limit)
        break
    except OverflowError:
        _csv_limit //= 10

# Optional plotting dependency (core forensic engine requires stdlib only)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    gridspec = None
    PdfPages = None
    Line2D = None
    Patch = None
    Rectangle = None
    HAS_MATPLOTLIB = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    pd = None
    HAS_PANDAS = False


# =============================================================================
# CONSTANTS & DEFAULT CONFIGURATION
# =============================================================================
EXCLUDED_SAMPLES = {"sample_14", "sample_56"}
MISSING_TOKENS = {"", "nan", "none", "na", "null", "n/a", "-", "inf", "-inf"}

# Canonical UniProt P63208-1 (SKP1_HUMAN, 163 aa)
BUILTIN_SEQUENCES: dict[str, tuple[str, str]] = {
    "SKP1": (
        "P63208-1",
        "MPSIKLQSSDGEIFEVDVEIAKQSVTIKTMLEDLGMDDEGDDDPVPLPNVNAAILKK"
        "VIQWCTHHKDDPPPPEDDENKEK"
        "RTDDIPVWDQEFLKVDQGTLFELILAANYLDIKGLLDVTCK"
        "TVANMIKGKTPEEIRKTFNIKNDFTEEEEAQVRKENQWCEEK",
    ),
}
BUILTIN_ACCESSIONS: dict[str, list[str]] = {
    "SKP1": ["P63208"],
}

_UNIPROT_ISOFORM_RE = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})-\d+$",
    flags=re.IGNORECASE,
)
_UNIPROT_ACC_RE = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$",
    flags=re.IGNORECASE,
)

# Run specifications matching the three GALD IP experiments
RUN_SPECS = [
    {
        "experiment": "IP1",
        "run_key": "run4",
        "mq_req_id": "0876",
        "fp_subdir": "run4_results",
        "fp_no_mbr_subdirs": ["run4_results", "run4"],
        "annot_file": "experiment_annotation_run4_R876.tsv",
        "cache_mq_key": "run4_no_LB",
        "cache_fp_key": "run4",
        "has_lb": False,
    },
    {
        "experiment": "IP2",
        "run_key": "run5",
        "mq_req_id": "1101",
        "fp_subdir": "run5_results",
        "fp_no_mbr_subdirs": ["run5_results", "run5"],
        "annot_file": "experiment_annotation_run5_R1101.tsv",
        "cache_mq_key": "run5_no_LB",
        "cache_fp_key": "run5",
        "has_lb": False,
    },
    {
        "experiment": "IP3",
        "run_key": "run6",
        "mq_req_id": "1344",
        "fp_subdir": "run6_results_with_LB",
        "fp_no_mbr_subdirs": ["run6_with_LB", "run6_results_with_LB", "run6"],
        "annot_file": "experiment_annotation_run6_R1344.tsv",
        "cache_mq_key": "run6_with_LB",
        "cache_fp_key": "run6_with_LB",
        "has_lb": True,
    },
]

# Cohort display order & labels (repository terminology rules)
COHORT_GALD = "GALD mothers"
COHORT_NORMAL = "Unaffected mothers"
COHORT_SPOUSE = "GALD spouses"
COHORT_GALD_LB = "GALD mothers (neg. ctrl)"
COHORT_NORMAL_LB = "Unaffected mothers (neg. ctrl)"
COHORT_SPOUSE_LB = "GALD spouses (neg. ctrl)"


# =============================================================================
# 1. PURE-PYTHON HELPERS: NUMERIC, MATH & EXACT STATISTICS
# =============================================================================
def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if s.lower() in MISSING_TOKENS:
        return None
    try:
        x = float(s)
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    except ValueError:
        return None


def _to_int(val: Any) -> int | None:
    x = _to_float(val)
    if x is None:
        return None
    return int(round(x))


def _fmt(val: Any, digits: int = 3) -> str:
    if val is None:
        return "-"
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return "-"
        if 0 < abs(val) < 1e-3:
            return f"{val:.2e}"
        return f"{val:.{digits}f}"
    s = str(val).strip()
    return s if s else "-"


def _percentile_sorted(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def percentile_rank(val: float | None, values: list[float]) -> float | None:
    """Empirical percentile rank (0-100) using <= definition."""
    if val is None or not values:
        return None
    clean = [v for v in values if v is not None and not math.isnan(v)]
    if not clean:
        return None
    return 100.0 * sum(1 for v in clean if v <= val) / len(clean)


def dist_summary(values: list[float], target: float | None = None) -> dict[str, Any]:
    """Return distribution quantiles, mean, and optional target percentile rank."""
    clean = sorted(v for v in values if v is not None and not math.isnan(v))
    if not clean:
        return {
            "n": 0,
            "min": None,
            "p10": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "max": None,
            "mean": None,
            "target_pct": None,
        }
    return {
        "n": len(clean),
        "min": clean[0],
        "p10": _percentile_sorted(clean, 10.0),
        "p25": _percentile_sorted(clean, 25.0),
        "median": _percentile_sorted(clean, 50.0),
        "p75": _percentile_sorted(clean, 75.0),
        "p90": _percentile_sorted(clean, 90.0),
        "max": clean[-1],
        "mean": sum(clean) / len(clean),
        "target_pct": percentile_rank(target, clean) if target is not None else None,
    }


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _hypergeom_pmf(k: int, n_row1: int, n_row2: int, n_col1: int) -> float:
    total = n_row1 + n_row2
    if k < max(0, n_col1 - n_row2) or k > min(n_row1, n_col1):
        return 0.0
    if total <= 1000:
        return (math.comb(n_row1, k) * math.comb(n_row2, n_col1 - k)) / math.comb(total, n_col1)
    log_p = _log_comb(n_row1, k) + _log_comb(n_row2, n_col1 - k) - _log_comb(total, n_col1)
    return math.exp(log_p)


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> dict[str, float]:
    """
    Pure-Python exact Fisher's test on [[a, b], [c, d]]:
      a = case detected, b = case absent
      c = ctrl detected, d = ctrl absent
    Returns odds_ratio, p_greater (case > ctrl), and p_two_sided.
    """
    if any(x < 0 for x in (a, b, c, d)):
        raise ValueError(f"Negative cell in 2x2 table: {(a, b, c, d)}")
    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2
    if total == 0 or row1 == 0 or row2 == 0:
        return {"odds_ratio": float("nan"), "p_greater": 1.0, "p_two_sided": 1.0}

    k_min = max(0, col1 - row2)
    k_max = min(row1, col1)
    p_obs = _hypergeom_pmf(a, row1, row2, col1)
    p_greater = sum(_hypergeom_pmf(k, row1, row2, col1) for k in range(a, k_max + 1))
    tol = max(1e-12, p_obs * 1e-10)
    p_two = sum(
        p for k in range(k_min, k_max + 1)
        if (p := _hypergeom_pmf(k, row1, row2, col1)) <= p_obs + tol
    )
    if b * c == 0:
        or_val = float("inf") if a * d > 0 else float("nan")
    else:
        or_val = (a * d) / (b * c)
    return {
        "odds_ratio": or_val,
        "p_greater": min(1.0, max(0.0, p_greater)),
        "p_two_sided": min(1.0, max(0.0, p_two)),
    }


def exact_mcnemar_binomial(liver_only: int, lb_only: int) -> float:
    """Exact two-sided binomial test (p=0.5) on discordant pairs."""
    n = liver_only + lb_only
    if n <= 0:
        return 1.0
    k = min(liver_only, lb_only)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    else:
        tail = sum(math.exp(_log_comb(n, i) - n * math.log(2.0)) for i in range(0, k + 1))
    return min(1.0, 2.0 * tail)


# =============================================================================
# 2. REFERENCE SEQUENCE & IN SILICO TRYPTIC DIGESTION ENGINE
# =============================================================================
def clean_aa_sequence(seq: str) -> str:
    return re.sub(r"[^A-Z]", "", str(seq).upper())


def strip_peptide_mods(seq: str) -> str:
    """Remove bracketed/parenthesized modification tags and flanking AA dots."""
    s = str(seq).strip()
    if "." in s:
        parts = s.split(".")
        if len(parts) >= 3 and len(parts[0]) <= 2 and len(parts[-1]) <= 2:
            s = ".".join(parts[1:-1])
    s = re.sub(r"[\[\(][^\]\)]*[\]\)]", "", s)
    s = s.lstrip("_").rstrip("_")
    return re.sub(r"[^A-Z]", "", s.upper())


def load_reference_sequence(
    gene: str,
    accessions: list[str] | None = None,
    fasta_path: str | Path | None = None,
    sequence_override: str | None = None,
) -> tuple[str, str, str]:
    """Return (accession_label, clean_sequence, source_note)."""
    g_up = gene.strip().upper()
    if sequence_override:
        seq = clean_aa_sequence(sequence_override)
        acc = accessions[0] if accessions else g_up
        return acc, seq, "CLI --sequence"

    if fasta_path:
        fp = Path(fasta_path).expanduser()
        if fp.exists():
            acc_targets = {normalize_accession(a).upper() for a in (accessions or []) if a}
            header_cur = None
            chunks: list[str] = []
            entries: list[tuple[str, str]] = []
            with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith(">"):
                        if header_cur is not None:
                            entries.append((header_cur, clean_aa_sequence("".join(chunks))))
                        header_cur = line[1:]
                        chunks = []
                    else:
                        chunks.append(line)
                if header_cur is not None:
                    entries.append((header_cur, clean_aa_sequence("".join(chunks))))

            best_entry = None
            for hdr, seq in entries:
                hdr_up = hdr.upper()
                gn_match = re.search(r"\bGN=([^\s]+)", hdr_up)
                hdr_acc = normalize_accession(hdr.split()[0]).upper()
                if (gn_match and gn_match.group(1) == g_up) or (hdr_acc in acc_targets):
                    if best_entry is None or ("SP|" in hdr_up and "SP|" not in best_entry[0].upper()):
                        best_entry = (hdr, seq)
            if best_entry is not None:
                acc_lbl = normalize_accession(best_entry[0].split()[0], strip_isoform=False)
                return acc_lbl, best_entry[1], f"FASTA ({fp.name})"

    if g_up in BUILTIN_SEQUENCES:
        acc_lbl, seq = BUILTIN_SEQUENCES[g_up]
        return acc_lbl, clean_aa_sequence(seq), "Built-in canonical UniProt"

    return "", "", "Unavailable (supply --fasta or --sequence for coordinate/tryptic mapping)"


def insilico_tryptic_digest(
    seq: str,
    enzyme: str = "trypsin_p",
    min_len: int = 7,
    max_len: int = 50,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Perform 0-missed-cleavage in silico digestion.
    enzyme='trypsin_p' cleaves after K/R even before P; 'trypsin' obeys proline rule.
    """
    ref = clean_aa_sequence(seq)
    if not ref:
        return [], {
            "ref_len": 0,
            "n_total_peptides": 0,
            "n_observable_min_max": 0,
            "n_observable_7_30": 0,
            "observable_aa_min_max": 0,
            "observable_pct_min_max": None,
            "observable_aa_7_30": 0,
            "observable_pct_7_30": None,
        }

    pattern = r"[KR]" if enzyme == "trypsin_p" else r"[KR](?!P)"
    cuts = [m.end() for m in re.finditer(pattern, ref)]
    pts = [0] + cuts
    if pts[-1] != len(ref):
        pts.append(len(ref))

    peptides: list[dict[str, Any]] = []
    obs_aa_main: set[int] = set()
    obs_aa_strict: set[int] = set()
    n_obs_main = 0
    n_obs_strict = 0

    for idx_a, idx_b in zip(pts, pts[1:]):
        if idx_b <= idx_a:
            continue
        pseq = ref[idx_a:idx_b]
        plen = len(pseq)
        obs_main = min_len <= plen <= max_len
        obs_strict = 7 <= plen <= 30
        if obs_main:
            n_obs_main += 1
            obs_aa_main.update(range(idx_a, idx_b))
        if obs_strict:
            n_obs_strict += 1
            obs_aa_strict.update(range(idx_a, idx_b))

        n_cys = pseq.count("C")
        n_met = pseq.count("M")
        acidic_frac = (pseq.count("D") + pseq.count("E")) / plen
        has_poly_pro = "PPP" in pseq
        notes: list[str] = []
        if not obs_main:
            notes.append(f"too_short(<{min_len}aa)" if plen < min_len else f"too_long(>{max_len}aa)")
        if n_cys:
            notes.append(f"{n_cys}xCys(CAM)")
        if n_met:
            notes.append(f"{n_met}xMet(ox)")
        if acidic_frac >= 0.35:
            notes.append(f"acidic({100*acidic_frac:.0f}%DE)")
        if has_poly_pro:
            notes.append("poly-Pro")
        if idx_a > 0 and ref[idx_a - 1] in ("K", "R") and idx_a >= 2 and ref[idx_a - 2] in ("K", "R"):
            notes.append("adj_dibasic_N")
        if idx_b < len(ref) and ref[idx_b] in ("K", "R"):
            notes.append("adj_dibasic_C")
        if idx_a == 0 and pseq.startswith("M"):
            notes.append("protein_N_term")

        peptides.append({
            "Start": idx_a + 1,
            "End": idx_b,
            "Peptide_Sequence": pseq,
            "Length": plen,
            "Observable_MinMax": obs_main,
            "Observable_7_30": obs_strict,
            "N_Cys": n_cys,
            "N_Met": n_met,
            "Acidic_Frac_DE": round(acidic_frac, 3),
            "Has_PolyPro": has_poly_pro,
            "Biophysical_Notes": "; ".join(notes) if notes else "-",
        })

    ref_len = len(ref)
    summary = {
        "ref_len": ref_len,
        "n_total_peptides": len(peptides),
        "n_observable_min_max": n_obs_main,
        "n_observable_7_30": n_obs_strict,
        "observable_aa_min_max": len(obs_aa_main),
        "observable_pct_min_max": round(100.0 * len(obs_aa_main) / ref_len, 1),
        "observable_aa_7_30": len(obs_aa_strict),
        "observable_pct_7_30": round(100.0 * len(obs_aa_strict) / ref_len, 1),
        "observable_positions": obs_aa_main,
    }
    return peptides, summary


def map_peptide_to_reference(
    peptide_seq: str,
    ref_seq: str,
    enzyme: str = "trypsin_p",
) -> dict[str, Any]:
    """Map peptide onto canonical sequence, checking tryptic termini & missed cleavages."""
    p_clean = strip_peptide_mods(peptide_seq)
    ref = clean_aa_sequence(ref_seq)
    if not p_clean or not ref:
        return {
            "start": None,
            "end": None,
            "coords": "-",
            "in_reference": None,
            "n_term_tryptic": None,
            "c_term_tryptic": None,
            "tryptic_status": "No reference",
            "missed_cleavages_ref": None,
            "prev_aa_ref": "-",
            "next_aa_ref": "-",
        }
    idx = ref.find(p_clean)
    if idx == -1:
        return {
            "start": None,
            "end": None,
            "coords": "unmapped",
            "in_reference": False,
            "n_term_tryptic": False,
            "c_term_tryptic": False,
            "tryptic_status": "Unmapped (variant/isoform/other protein?)",
            "missed_cleavages_ref": None,
            "prev_aa_ref": "-",
            "next_aa_ref": "-",
        }
    end_excl = idx + len(p_clean)
    prev_aa = ref[idx - 1] if idx > 0 else "-"
    next_aa = ref[end_excl] if end_excl < len(ref) else "-"

    def _is_cut_before(pos: int) -> bool:
        if pos == 0:
            return True
        if pos == 1 and ref[0] == "M":
            return True  # Initiator Met cleavage
        aa_prev = ref[pos - 1]
        aa_curr = ref[pos]
        if aa_prev not in ("K", "R"):
            return False
        if enzyme != "trypsin_p" and aa_curr == "P":
            return False
        return True

    def _is_cut_after(pos_excl: int) -> bool:
        if pos_excl == len(ref):
            return True
        aa_last = ref[pos_excl - 1]
        aa_next = ref[pos_excl]
        if aa_last not in ("K", "R"):
            return False
        if enzyme != "trypsin_p" and aa_next == "P":
            return False
        return True

    n_ok = _is_cut_before(idx)
    c_ok = _is_cut_after(end_excl)
    if n_ok and c_ok:
        if idx == 0 or (idx == 1 and ref[0] == "M") or end_excl == len(ref):
            t_status = "Fully tryptic (protein terminus)"
        else:
            t_status = "Fully tryptic"
    elif n_ok or c_ok:
        t_status = "Semi-tryptic"
    else:
        t_status = "Non-tryptic"

    internal = p_clean[:-1]
    if enzyme == "trypsin_p":
        mc = len(re.findall(r"[KR]", internal))
    else:
        mc = 0
        for i, ch in enumerate(internal):
            if ch in ("K", "R") and p_clean[i + 1] != "P":
                mc += 1

    return {
        "start": idx + 1,
        "end": end_excl,
        "coords": f"{idx + 1}-{end_excl}",
        "in_reference": True,
        "n_term_tryptic": n_ok,
        "c_term_tryptic": c_ok,
        "tryptic_status": t_status,
        "missed_cleavages_ref": mc,
        "prev_aa_ref": prev_aa,
        "next_aa_ref": next_aa,
    }


def calc_sequence_coverage(
    seqs: list[str],
    ref_seq: str,
    observable_positions: set[int] | None = None,
) -> dict[str, Any]:
    """Compute exact non-redundant AA coverage and observable-backbone coverage."""
    ref = clean_aa_sequence(ref_seq)
    if not ref:
        return {
            "covered_aa": 0,
            "ref_len": 0,
            "coverage_pct": None,
            "observable_aa": 0,
            "observable_cov_pct": None,
            "n_mapped_peps": 0,
            "n_unmapped_peps": 0,
            "covered_positions": set(),
        }
    covered: set[int] = set()
    n_mapped = 0
    n_unmapped = 0
    for s in sorted(set(seqs)):
        p = strip_peptide_mods(s)
        if not p:
            continue
        start = ref.find(p)
        if start != -1:
            covered.update(range(start, start + len(p)))
            n_mapped += 1
        else:
            n_unmapped += 1
    cov_pct = 100.0 * len(covered) / len(ref)
    if observable_positions:
        obs_len = len(observable_positions)
        obs_hit = len(covered & observable_positions)
        obs_cov_pct = 100.0 * obs_hit / obs_len if obs_len > 0 else None
    else:
        obs_len = 0
        obs_cov_pct = None
    return {
        "covered_aa": len(covered),
        "ref_len": len(ref),
        "coverage_pct": round(cov_pct, 2),
        "observable_aa": obs_len,
        "observable_cov_pct": round(obs_cov_pct, 2) if obs_cov_pct is not None else None,
        "n_mapped_peps": n_mapped,
        "n_unmapped_peps": n_unmapped,
        "covered_positions": covered,
    }


def evaluate_coverage_expectation(
    obs_cov_pct: float | None,
    obs_backbone_cov_pct: float | None,
    size_peer_stats: dict[str, Any],
    abund_peer_stats: dict[str, Any],
    n_unique_peps: int,
) -> tuple[str, str]:
    """
    Transparently compare observed sequence coverage against empirical size-matched
    and size+abundance-matched peers from the same run and engine.
    """
    if obs_cov_pct is None or obs_cov_pct <= 0.0 or n_unique_peps == 0:
        return "Not detected (0%)", "No mapped peptides detected on reference sequence."

    s_p10 = size_peer_stats.get("p10")
    s_p25 = size_peer_stats.get("p25")
    s_med = size_peer_stats.get("median")
    s_p75 = size_peer_stats.get("p75")
    s_pct = size_peer_stats.get("target_pct")
    a_p10 = abund_peer_stats.get("p10")
    a_p25 = abund_peer_stats.get("p25")
    a_med = abund_peer_stats.get("median")
    a_pct = abund_peer_stats.get("target_pct")

    if s_med is None:
        return "Insufficient peers", "Too few size-matched peer proteins to establish expectation."

    detail_parts = [f"Obs {obs_cov_pct:.1f}% ({n_unique_peps} peps)"]
    if obs_backbone_cov_pct is not None:
        detail_parts.append(f"backbone {obs_backbone_cov_pct:.1f}%")
    detail_parts.append(
        f"size-peer med {s_med:.1f}% (IQR {_fmt(s_p25, 1)}-{_fmt(s_p75, 1)}%, P{_fmt(s_pct, 0)})"
    )
    if a_med is not None:
        detail_parts.append(
            f"size+abund-peer med {a_med:.1f}% (P{_fmt(a_pct, 0)})"
        )
    detail = "; ".join(detail_parts)

    if s_p75 is not None and obs_cov_pct > s_p75:
        return "Above size-matched expectation (>P75)", detail
    if s_p25 is not None and obs_cov_pct >= s_p25:
        return "Within size-matched expectation (P25-P75)", detail
    # Below size-matched P25: check whether abundance explains low coverage
    if a_p25 is not None and obs_cov_pct >= a_p25 and n_unique_peps >= 2:
        return "Below size-matched median, consistent with abundance-matched peers", detail
    if a_p10 is not None and obs_cov_pct >= a_p10 and n_unique_peps >= 2:
        return "Below size-matched median, consistent with abundance-matched peers", detail
    return "Below both size- and abundance-matched expectations (<P10 or single-peptide outlier)", detail


# =============================================================================
# 3. UNFILTERED TARGET MATCHING, ACCESSION NORMALIZATION & COLUMN PARSING
# =============================================================================
def normalize_accession(token: str, strip_isoform: bool = True) -> str:
    """Extract canonical UniProt accession, handling sp|/tr|/CON__/rev_ prefixes."""
    s = str(token).strip()
    if not s or s.lower() in MISSING_TOKENS:
        return ""
    s = re.sub(r"^(?:rev_|decoy_|con__)", "", s, flags=re.IGNORECASE).strip()
    if "|" in s:
        parts = [p.strip() for p in s.split("|")]
        if len(parts) >= 2 and parts[0].lower() in {"sp", "tr", "con", "rev", "sw", "db"} and parts[1]:
            s = parts[1]
        elif len(parts) >= 2 and parts[1]:
            s = parts[1]
        else:
            s = next((p for p in parts if p and p.lower() not in {"sp", "tr", "con", "rev"}), s)
    s = s.split()[0].strip()
    s = re.sub(r"^(?:rev_|decoy_|con__)", "", s, flags=re.IGNORECASE).strip()
    if strip_isoform and _UNIPROT_ISOFORM_RE.match(s):
        s = s.rsplit("-", 1)[0]
    return s


def _split_tokens(val: Any) -> list[str]:
    if val is None:
        return []
    s = str(val).strip()
    if not s or s.lower() in MISSING_TOKENS:
        return []
    return [tok.strip() for tok in re.split(r"[;,]", s) if tok.strip()]


def row_matches_target(
    row: dict[str, str],
    gene_cols: list[str],
    prot_cols: list[str],
    target_gene: str,
    target_accessions: set[str],
    pg_id_col: str | None = None,
    linked_pg_ids: set[str] | None = None,
    extra_prot_ids: set[str] | None = None,
) -> tuple[bool, str]:
    """
    Match a raw table row against target gene/accessions/protein IDs BEFORE any
    contaminant, decoy, site-only, or intensity filtering.
    Returns (matched, match_reason).
    """
    g_up = target_gene.strip().upper()
    acc_up = {normalize_accession(a).upper() for a in target_accessions if a}
    extra_up = {normalize_accession(a).upper() for a in (extra_prot_ids or set()) if a}

    for col in gene_cols:
        val = row.get(col, "")
        for tok in _split_tokens(val):
            tok_clean = re.sub(r"^(?:rev_|con__)", "", tok, flags=re.IGNORECASE).strip().upper()
            if tok_clean == g_up:
                return True, f"gene:{col}"

    for col in prot_cols:
        val = row.get(col, "")
        for tok in _split_tokens(val):
            acc = normalize_accession(tok, strip_isoform=True).upper()
            if acc and acc in acc_up:
                return True, f"accession:{col}"
            if acc and acc in extra_up:
                return True, f"linked_protein:{col}"
            # Entry-name fallback (e.g., SKP1_HUMAN)
            if f"{g_up}_HUMAN" in tok.upper():
                return True, f"entry_name:{col}"

    if pg_id_col and linked_pg_ids:
        val = row.get(pg_id_col, "")
        for tok in _split_tokens(val):
            if tok in linked_pg_ids:
                return True, f"pg_id:{pg_id_col}"

    return False, ""


def extract_sample_num(s_name: Any) -> int | None:
    s = str(s_name).strip()
    m = re.search(r"sample[_\s-]*(\d+)", s, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    m_s = re.search(r"(?<![a-z0-9])s(\d+)(?!\d)", s, flags=re.IGNORECASE)
    if m_s:
        return int(m_s.group(1))
    m_num = re.search(r"(\d+)", s)
    return int(m_num.group(1)) if m_num else None


_PLATE_SLOT_RE = re.compile(r"(?<![a-z0-9])s\d+-[a-h]\d+(?![a-z0-9])", flags=re.IGNORECASE)


def _strip_plate_slot(text: str) -> str:
    return _PLATE_SLOT_RE.sub("", text)


def extract_mq_sample_id(
    header: str,
    prefix: str,
    valid_samples: set[str] | None = None,
) -> str | None:
    """
    Strictly extract 'sample_<N>' from a MaxQuant per-sample column header
    matching '<prefix> <sample_token>', rejecting global summary columns and
    stripping Bruker/Evosep plate-slot tokens (e.g., S1-A1, S1-B2).
    """
    h = header.strip()
    if not h.lower().startswith(prefix.lower() + " "):
        return None
    rest = h[len(prefix):].strip()
    if not rest:
        return None
    low = rest.lower()
    if low.endswith("not normalized"):
        return None

    cleaned = _strip_plate_slot(rest).strip()
    patterns = (
        re.compile(r"sample[_\s-]*(\d+)", flags=re.IGNORECASE),
        re.compile(r"_s(\d+)(?![0-9-])", flags=re.IGNORECASE),
        re.compile(r"(?<![a-z0-9])s(\d+)(?![0-9-])", flags=re.IGNORECASE),
        re.compile(r"^0*(\d+)(?:$|[_\s-])"),
        re.compile(r"(\d+)"),
    )
    for pat in patterns:
        for m in pat.finditer(cleaned):
            cand = f"sample_{int(m.group(1))}"
            if valid_samples is None or cand in valid_samples:
                return cand
    return None


def extract_mq_value_sample_id(
    raw_value: str,
    valid_samples: set[str] | None = None,
    allow_trailing_num: bool = False,
) -> str | None:
    """Extract 'sample_<N>' from MaxQuant evidence.txt/msms.txt or FragPipe folder/spectrum values."""
    s = str(raw_value).strip()
    if not s or s.lower() in MISSING_TOKENS:
        return None
    cleaned = _strip_plate_slot(s).strip()
    patterns = [
        re.compile(r"sample[_\s-]*(\d+)", flags=re.IGNORECASE),
        re.compile(r"_s(\d+)(?![0-9-])", flags=re.IGNORECASE),
        re.compile(r"(?<![a-z0-9])s(\d+)(?![0-9-])", flags=re.IGNORECASE),
        re.compile(r"^0*(\d+)(?:$|[_\s-])"),
    ]
    if allow_trailing_num and "." not in cleaned:
        patterns.append(re.compile(r"(\d+)$"))
    for pat in patterns:
        for m in pat.finditer(cleaned):
            cand = f"sample_{int(m.group(1))}"
            if valid_samples is None or cand in valid_samples:
                return cand
    return None


def extract_fp_sample_id(
    header: str,
    suffix: str,
    forbidden_suffixes: tuple[str, ...] = (),
    forbidden_prefixes: tuple[str, ...] = (),
    valid_samples: set[str] | None = None,
) -> str | None:
    """
    Strictly extract 'sample_<N>' from a FragPipe per-sample column header
    ending in ' <suffix>', while rejecting more-specific column variants.
    """
    h = header.strip()
    low = h.lower()
    for fp in forbidden_prefixes:
        if low.startswith(fp.lower()):
            return None
    for fs in forbidden_suffixes:
        if low.endswith(" " + fs.lower()):
            return None
    target_sfx = " " + suffix.lower()
    if not low.endswith(target_sfx):
        return None
    prefix = h[: len(h) - len(target_sfx)].strip()
    if not prefix:
        return None

    m_s = re.search(r"_s(\d+)(?!\d)", prefix, flags=re.IGNORECASE)
    if m_s:
        cand = f"sample_{int(m_s.group(1))}"
    else:
        m_samp = re.search(r"sample[_\s-]*(\d+)", prefix, flags=re.IGNORECASE)
        if m_samp:
            cand = f"sample_{int(m_samp.group(1))}"
        else:
            m_trail = re.search(r"(\d+)$", prefix)
            cand = f"sample_{int(m_trail.group(1))}" if m_trail else None

    if cand is None:
        return None
    if valid_samples is not None and cand not in valid_samples:
        return None
    return cand


def normalize_cohort_group(raw_group: str) -> str:
    up = str(raw_group).strip().upper()
    if "SPOUSE" in up:
        return COHORT_SPOUSE
    if "HEALTHY" in up or "NORMAL" in up or "UNAFFECTED" in up or "DONOR" in up or "CTRL" in up:
        return COHORT_NORMAL
    if "GALD" in up and "NON" not in up:
        return COHORT_GALD
    return str(raw_group).strip()


def load_annotation_map(annot_path: Path) -> dict[str, dict[str, Any]]:
    """
    Load experiment annotation TSV (handles CRLF line endings cleanly).
    Returns sample_id -> {sample, condition_raw, group, sample_type, is_lb, cohort, sample_num, pair_key}.
    """
    out: dict[str, dict[str, Any]] = {}
    with open(annot_path, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            cleaned = {k.strip(): (v.strip() if v is not None else "") for k, v in row.items() if k is not None}
            samp = cleaned.get("sample", "")
            if not samp:
                continue
            cond = cleaned.get("condition", "")
            stype = cleaned.get("sample_type", "")
            snum = extract_sample_num(samp)
            st_low = stype.lower()
            if "buffer" in st_low or st_low == "lb" or " lb" in st_low or "_lb" in st_low:
                is_lb = True
            elif "liver" in st_low or "lysate" in st_low:
                is_lb = False
            else:
                is_lb = snum is not None and 43 <= snum <= 84
            grp = normalize_cohort_group(cond)
            cohort = f"{grp} (neg. ctrl)" if is_lb else grp
            # Strict Run 6 pairing: sample_k <-> sample_(k+42)
            pair_key = ""
            if snum is not None:
                if is_lb and snum > 42:
                    pair_key = f"sample_{snum - 42}"
                elif not is_lb and snum <= 42:
                    pair_key = samp
            out[samp] = {
                "sample": samp,
                "condition_raw": cond,
                "group": grp,
                "sample_type": stype,
                "is_lb": is_lb,
                "cohort": cohort,
                "sample_num": snum,
                "pair_key": pair_key,
            }
    return out


# =============================================================================
# 4. MEMORY-SAFE STREAMING TSV PRE-FILTER (for large evidence/msms/ion/psm files)
# =============================================================================
def stream_filter_tsv(
    tsv_path: Path,
    search_tokens: set[str],
    match_cols: list[str] | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    """
    Scan arbitrarily large TSV files line-by-line using cheap case-insensitive
    token matching before constructing dicts ONLY for matching rows.
    """
    toks_low = {t.strip().lower() for t in search_tokens if t and len(t.strip()) >= 3}
    if not tsv_path.exists() or not toks_low:
        return [], []

    toks_list = sorted(toks_low)
    matched_rows: list[dict[str, str]] = []
    with open(tsv_path, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        header_line = fh.readline()
        if not header_line:
            return [], []
        headers = [h.strip() for h in header_line.rstrip("\r\n").split("\t")]
        col_indices = None
        if match_cols:
            idx_list = [i for i, h in enumerate(headers) if h in match_cols]
            if idx_list:
                col_indices = idx_list

        for raw_line in fh:
            line_low = raw_line.lower()
            if not any(tok in line_low for tok in toks_list):
                continue
            fields = raw_line.rstrip("\r\n").split("\t")
            if col_indices is not None:
                hay = "\t".join(fields[i] for i in col_indices if i < len(fields)).lower()
                if not any(tok in hay for tok in toks_list):
                    continue
            row = {headers[i]: (fields[i].strip() if i < len(fields) else "") for i in range(len(headers))}
            matched_rows.append(row)

    return headers, matched_rows


# =============================================================================
# 5. PATH DISCOVERY HELPERS
# =============================================================================
def _find_annotation_file(annot_name: str, annot_dir_override: str | None) -> Path | None:
    script_dir = Path(__file__).resolve().parent
    candidates = []
    if annot_dir_override:
        candidates.append(Path(annot_dir_override).expanduser())
    candidates.extend([
        Path("../experiment_annotation"),
        Path("/home/local/s215065/data_analysis/experiment_annotation"),
        script_dir.parent.parent / "annotation_folder",
    ])
    for base in candidates:
        p = base / annot_name
        if p.exists():
            return p.resolve()
    return None


def _find_mq_txt_dir(req_id: str, mq_base: str) -> Path | None:
    base = Path(mq_base).expanduser()
    if not base.exists():
        return None
    padded = f"R{int(str(req_id).lstrip('R')):04d}"
    unpadded = f"R{int(str(req_id).lstrip('R'))}"
    cands = list(base.glob(f"*{padded}*")) + list(base.glob(f"*{unpadded}*"))
    found_dirs: set[Path] = set()
    for cand in cands:
        if cand.is_dir():
            for match in cand.rglob("proteinGroups.txt"):
                found_dirs.add(match.parent.resolve())
    if not found_dirs:
        return None
    ranked = sorted(
        found_dirs,
        key=lambda d: (-(int((d / "evidence.txt").exists()) + int((d / "msms.txt").exists())), str(d)),
    )
    return ranked[0]


def _find_fp_dir(base_candidates: list[str], subdirs: list[str]) -> Path | None:
    for b in base_candidates:
        bp = Path(b).expanduser()
        if not bp.exists():
            continue
        for sd in subdirs:
            d = bp / sd
            if d.is_dir() and (d / "combined_protein.tsv").exists():
                return d
    return None


# =============================================================================
# 6. RAW MAXQUANT & FRAGPIPE PARSERS
# =============================================================================
def _is_mq_flag_set(val: str) -> bool:
    return str(val).strip() == "+"


def _is_fp_contam(row: dict[str, str]) -> bool:
    if "Is Contaminant" in row:
        if str(row["Is Contaminant"]).strip().lower() in {"true", "1", "yes"}:
            return True
    for c in ("Protein", "Protein ID"):
        v = str(row.get(c, "")).lower()
        if v.startswith("rev_") or "contam" in v or v.startswith("con__"):
            return True
    return False


def _is_fp_decoy(row: dict[str, str]) -> bool:
    for c in ("Protein", "Protein ID"):
        if str(row.get(c, "")).lower().startswith("rev_"):
            return True
    return False


def _is_msms_label_mq(val: str) -> bool:
    low = str(val).strip().lower()
    return "ms/ms" in low or "msms" in low


def _is_mbr_label_mq(val: str) -> bool:
    low = str(val).strip().lower()
    if not low or "unmatch" in low or low in {"none", "na", "nan", "-"}:
        return False
    return "by matching" in low or low in {"match", "matched", "mbr"} or "multi-match" in low


def _is_msms_label_fp(val: str) -> bool:
    low = str(val).strip().lower()
    return "ms/ms" in low or "msms" in low


def _is_mbr_label_fp(val: str) -> bool:
    low = str(val).strip().lower()
    if not low or "unmatch" in low or low in {"none", "na", "nan", "0", "false", "-"}:
        return False
    return "mbr" in low or low in {"match", "matched", "by matching"}


def parse_raw_maxquant(
    txt_dir: Path,
    annot_map: dict[str, dict[str, Any]],
    experiment: str,
    target_gene: str,
    target_accessions: set[str],
    ref_seq: str,
    obs_positions: set[int] | None,
    skip_psm_scan: bool = False,
) -> dict[str, Any]:
    """Parse unfiltered MaxQuant proteinGroups.txt, peptides.txt, evidence.txt, msms.txt."""
    engine = "MaxQuant_MBR"
    valid_samples = set(annot_map.keys())
    prot_file = txt_dir / "proteinGroups.txt"
    pep_file = txt_dir / "peptides.txt"

    pg_rows: list[dict[str, Any]] = []
    linked_pg_ids: set[str] = set()
    linked_prot_ids: set[str] = set()

    # Peer distributions (clean, liver-detected rows)
    peer_prot_scores: list[float] = []
    peer_prot_qvals: list[float] = []
    peer_prot_peps: list[float] = []
    peer_cov_records: list[tuple[float, float, float | None]] = []  # (len, cov_pct, liver_mean_log2)

    # Target per-sample maps (protein-level)
    prot_lfq_by_samp: dict[str, float] = {}
    prot_raw_by_samp: dict[str, float] = {}
    prot_msms_flag_by_samp: dict[str, bool] = {}
    prot_mbr_flag_by_samp: dict[str, bool] = {}
    prot_msms_cnt_by_samp: dict[str, int] = {}
    prot_pep_cnt_by_samp: dict[str, int] = {}

    if prot_file.exists():
        with open(prot_file, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            headers = reader.fieldnames or []
            raw_lfq_headers = [c for c in headers if c.startswith("LFQ intensity ") and not c.lower().endswith("not normalized")]
            lfq_cols = {s: c for c in headers if (s := extract_mq_sample_id(c, "LFQ intensity", valid_samples))}
            mapped_hdrs = set(lfq_cols.values())
            unmapped_lfq = [c for c in raw_lfq_headers if c not in mapped_hdrs]
            if unmapped_lfq:
                print(
                    f"[WARN] {experiment} MaxQuant: {len(lfq_cols)}/{len(raw_lfq_headers)} "
                    f"'LFQ intensity ' columns mapped to unique sample IDs "
                    f"(unmapped examples: {unmapped_lfq[:3]}). Check sample naming regex!"
                )
            raw_cols = {s: c for c in headers if (s := extract_mq_sample_id(c, "Intensity", valid_samples))}
            id_cols = {s: c for c in headers if (s := extract_mq_sample_id(c, "Identification type", valid_samples))}
            msms_cols = {s: c for c in headers if (s := extract_mq_sample_id(c, "MS/MS count", valid_samples))}
            pep_scols = {s: c for c in headers if (s := extract_mq_sample_id(c, "Peptides", valid_samples))}

            gene_cols = [c for c in ("Gene names", "Gene") if c in headers]
            prot_cols = [c for c in ("Protein IDs", "Majority protein IDs", "Fasta headers") if c in headers]
            pg_id_col = "id" if "id" in headers else None

            for row in reader:
                is_cont = _is_mq_flag_set(row.get("Potential contaminant", ""))
                is_rev = _is_mq_flag_set(row.get("Reverse", ""))
                is_site = _is_mq_flag_set(row.get("Only identified by site", ""))
                is_clean = not (is_cont or is_rev or is_site)

                # Compute liver-lysate LFQ stats (excluding outliers)
                liv_lfqs: list[float] = []
                for s, c in lfq_cols.items():
                    if s in EXCLUDED_SAMPLES or annot_map[s]["is_lb"]:
                        continue
                    v = _to_float(row.get(c))
                    if v is not None and v > 0:
                        liv_lfqs.append(math.log2(v))

                if is_clean and liv_lfqs:
                    sc = _to_float(row.get("Score"))
                    qv = _to_float(row.get("Q-value"))
                    pc = _to_float(row.get("Razor + unique peptides") or row.get("Peptides"))
                    seq_l = _to_float(row.get("Sequence length"))
                    cov_v = _to_float(row.get("Sequence coverage [%]"))
                    if sc is not None:
                        peer_prot_scores.append(sc)
                    if qv is not None:
                        peer_prot_qvals.append(qv)
                    if pc is not None:
                        peer_prot_peps.append(pc)
                    if seq_l is not None and cov_v is not None:
                        peer_cov_records.append((seq_l, cov_v, sum(liv_lfqs) / len(liv_lfqs)))

                matched, reason = row_matches_target(
                    row, gene_cols, prot_cols, target_gene, target_accessions
                )
                if not matched:
                    continue

                if pg_id_col and row.get(pg_id_col, "").strip():
                    linked_pg_ids.add(row[pg_id_col].strip())
                for pc_name in ("Protein IDs", "Majority protein IDs"):
                    for tok in _split_tokens(row.get(pc_name, "")):
                        acc = normalize_accession(tok)
                        if acc:
                            linked_prot_ids.add(acc)

                # Per-sample aggregation across any matched protein groups (max intensity, OR flags)
                for s, c in lfq_cols.items():
                    v = _to_float(row.get(c))
                    if v is not None and v > 0:
                        prot_lfq_by_samp[s] = max(prot_lfq_by_samp.get(s, 0.0), v)
                for s, c in raw_cols.items():
                    v = _to_float(row.get(c))
                    if v is not None and v > 0:
                        prot_raw_by_samp[s] = max(prot_raw_by_samp.get(s, 0.0), v)
                for s, c in id_cols.items():
                    txt = str(row.get(c, ""))
                    if _is_msms_label_mq(txt):
                        prot_msms_flag_by_samp[s] = True
                    elif _is_mbr_label_mq(txt):
                        prot_mbr_flag_by_samp[s] = True
                for s, c in msms_cols.items():
                    cnt = _to_int(row.get(c))
                    if cnt and cnt > 0:
                        prot_msms_cnt_by_samp[s] = max(prot_msms_cnt_by_samp.get(s, 0), cnt)
                for s, c in pep_scols.items():
                    cnt = _to_int(row.get(c))
                    if cnt and cnt > 0:
                        prot_pep_cnt_by_samp[s] = max(prot_pep_cnt_by_samp.get(s, 0), cnt)

                n_lfq_liv = len(liv_lfqs)
                n_lfq_lb = sum(
                    1 for s, c in lfq_cols.items()
                    if s not in EXCLUDED_SAMPLES and annot_map[s]["is_lb"]
                    and (_to_float(row.get(c)) or 0.0) > 0
                )
                n_raw_liv = sum(
                    1 for s, c in raw_cols.items()
                    if s not in EXCLUDED_SAMPLES and not annot_map[s]["is_lb"]
                    and (_to_float(row.get(c)) or 0.0) > 0
                )
                n_msms_liv = sum(
                    1 for s, c in id_cols.items()
                    if s not in EXCLUDED_SAMPLES and not annot_map[s]["is_lb"]
                    and _is_msms_label_mq(row.get(c, ""))
                )
                n_mbr_liv = sum(
                    1 for s, c in id_cols.items()
                    if s not in EXCLUDED_SAMPLES and not annot_map[s]["is_lb"]
                    and _is_mbr_label_mq(row.get(c, "")) and not _is_msms_label_mq(row.get(c, ""))
                )

                pg_rows.append({
                    "Experiment": experiment,
                    "Engine": engine,
                    "Source": "Raw_proteinGroups.txt",
                    "Match_Reason": reason,
                    "PG_ID": row.get("id", ""),
                    "Protein_IDs": row.get("Protein IDs", ""),
                    "Majority_Protein_IDs": row.get("Majority protein IDs", ""),
                    "N_Proteins_in_Group": _to_int(row.get("Number of proteins")),
                    "Gene_Names": row.get("Gene names", ""),
                    "Protein_Names": row.get("Protein names", ""),
                    "Contaminant_Flag": is_cont,
                    "Reverse_Flag": is_rev,
                    "SiteOnly_Flag": is_site,
                    "Sequence_Length": _to_int(row.get("Sequence length")),
                    "Mol_Weight_kDa": _to_float(row.get("Mol. weight [kDa]")),
                    "Total_Peptides": _to_int(row.get("Peptides")),
                    "Razor_Unique_Peptides": _to_int(row.get("Razor + unique peptides")),
                    "Unique_Peptides": _to_int(row.get("Unique peptides")),
                    "Engine_Coverage_Pct": _to_float(row.get("Sequence coverage [%]")),
                    "Engine_RazorUnique_Cov_Pct": _to_float(row.get("Unique + razor sequence coverage [%]")),
                    "Engine_Unique_Cov_Pct": _to_float(row.get("Unique sequence coverage [%]")),
                    "Score_or_Prob": _to_float(row.get("Score")),
                    "Q_Value": _to_float(row.get("Q-value")),
                    "Top_Pep_Prob": None,
                    "Total_MSMS_or_SpecCount": _to_int(row.get("MS/MS count")),
                    "Unique_SpecCount": None,
                    "N_Liver_LFQ_Pos": n_lfq_liv,
                    "N_LB_LFQ_Pos": n_lfq_lb,
                    "N_Liver_Raw_Pos": n_raw_liv,
                    "N_Liver_Direct_MSMS": n_msms_liv,
                    "N_Liver_MBR_Only": n_mbr_liv,
                    "Mean_Liver_Log2_LFQ": round(sum(liv_lfqs) / len(liv_lfqs), 3) if liv_lfqs else None,
                    "Indistinguishable_Proteins": "-",
                })

    # Attach protein score peer percentiles
    for r in pg_rows:
        r["Score_Peer_Pct"] = _round_or_none(percentile_rank(r["Score_or_Prob"], peer_prot_scores), 1)
        r["Peptide_Peer_Pct"] = _round_or_none(percentile_rank(_to_float(r["Razor_Unique_Peptides"]), peer_prot_peps), 1)
        r["Peer_N_Clean_Liver_PGs"] = len(peer_prot_scores)

    # Parse peptides.txt
    pep_records: list[dict[str, Any]] = []
    peer_pep_scores: list[float] = []
    peer_pep_peps: list[float] = []
    pep_seq_by_samp: dict[str, set[str]] = defaultdict(set)
    pep_msms_by_samp: dict[str, set[str]] = defaultdict(set)
    pep_mbr_by_samp: dict[str, set[str]] = defaultdict(set)
    pep_raw_by_samp: dict[str, dict[str, float]] = defaultdict(dict)

    if pep_file.exists():
        with open(pep_file, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            headers = reader.fieldnames or []
            raw_cols = {s: c for c in headers if (s := extract_mq_sample_id(c, "Intensity", valid_samples))}
            lfq_cols = {s: c for c in headers if (s := extract_mq_sample_id(c, "LFQ intensity", valid_samples))}
            id_cols = {s: c for c in headers if (s := extract_mq_sample_id(c, "Identification type", valid_samples))}
            exp_cols = {s: c for c in headers if (s := extract_mq_sample_id(c, "Experiment", valid_samples))}
            msms_cols = {s: c for c in headers if (s := extract_mq_sample_id(c, "MS/MS count", valid_samples))}
            gene_cols = [c for c in ("Gene names", "Gene") if c in headers]
            prot_cols = [c for c in ("Proteins", "Leading razor protein", "Leading proteins") if c in headers]
            pg_id_col = "Protein group IDs" if "Protein group IDs" in headers else None

            for row in reader:
                is_cont = _is_mq_flag_set(row.get("Potential contaminant", ""))
                is_rev = _is_mq_flag_set(row.get("Reverse", ""))
                if not (is_cont or is_rev):
                    sc = _to_float(row.get("Score"))
                    pv = _to_float(row.get("PEP"))
                    if sc is not None:
                        peer_pep_scores.append(sc)
                    if pv is not None:
                        peer_pep_peps.append(pv)

                matched, reason = row_matches_target(
                    row, gene_cols, prot_cols, target_gene, target_accessions,
                    pg_id_col=pg_id_col, linked_pg_ids=linked_pg_ids,
                    extra_prot_ids=linked_prot_ids,
                )
                if not matched:
                    continue

                seq_raw = str(row.get("Sequence", "")).strip()
                seq_clean = strip_peptide_mods(seq_raw)
                ref_map = map_peptide_to_reference(seq_clean, ref_seq)

                sample_hits: dict[str, dict[str, Any]] = {}
                for s in valid_samples:
                    raw_v = _to_float(row.get(raw_cols[s])) if s in raw_cols else None
                    lfq_v = _to_float(row.get(lfq_cols[s])) if s in lfq_cols else None
                    id_txt = str(row.get(id_cols[s], "")) if s in id_cols else ""
                    exp_cnt = _to_int(row.get(exp_cols[s])) if s in exp_cols else None
                    ms_cnt = _to_int(row.get(msms_cols[s])) if s in msms_cols else None
                    is_msms = _is_msms_label_mq(id_txt) or (ms_cnt is not None and ms_cnt > 0)
                    is_mbr = _is_mbr_label_mq(id_txt) and not is_msms
                    has_pos = (
                        (raw_v is not None and raw_v > 0)
                        or (lfq_v is not None and lfq_v > 0)
                        or (exp_cnt is not None and exp_cnt > 0)
                    )
                    if has_pos or is_msms or is_mbr:
                        sample_hits[s] = {
                            "raw": raw_v if (raw_v and raw_v > 0) else None,
                            "lfq": lfq_v if (lfq_v and lfq_v > 0) else None,
                            "msms": is_msms,
                            "mbr": is_mbr,
                            "msms_count": ms_cnt or 0,
                        }
                        if seq_clean:
                            pep_seq_by_samp[s].add(seq_clean)
                            if is_msms:
                                pep_msms_by_samp[s].add(seq_clean)
                            elif is_mbr:
                                pep_mbr_by_samp[s].add(seq_clean)
                            if raw_v is not None and raw_v > 0:
                                pep_raw_by_samp[s][seq_clean] = raw_v

                pep_records.append({
                    "Experiment": experiment,
                    "Engine": engine,
                    "Peptide_Sequence": seq_clean,
                    "Match_Reason": reason,
                    "Length": _to_int(row.get("Length")) or len(seq_clean),
                    "Coords_Ref": ref_map["coords"],
                    "In_Reference": ref_map["in_reference"],
                    "Engine_Start": _to_int(row.get("Start position")),
                    "Engine_End": _to_int(row.get("End position")),
                    "Tryptic_Status": ref_map["tryptic_status"],
                    "Missed_Cleavages": _to_int(row.get("Missed cleavages")),
                    "Proteins": row.get("Proteins", ""),
                    "Genes": row.get("Gene names", ""),
                    "Unique_Group": row.get("Unique (Groups)", ""),
                    "Unique_Protein": row.get("Unique (Proteins)", ""),
                    "Contaminant_Flag": is_cont,
                    "Reverse_Flag": is_rev,
                    "Charges": row.get("Charges", ""),
                    "Score_or_Prob": _to_float(row.get("Score")),
                    "PEP_or_Expect": _to_float(row.get("PEP")),
                    "Total_MSMS_or_Spec": _to_int(row.get("MS/MS Count") or row.get("MS/MS count")),
                    "sample_hits": sample_hits,
                    "n_cys": seq_clean.count("C"),
                    "n_met": seq_clean.count("M"),
                    "acidic_frac": round((seq_clean.count("D") + seq_clean.count("E")) / len(seq_clean), 3) if seq_clean else 0.0,
                })

    for pr in pep_records:
        pr["Score_Peer_Pct"] = _round_or_none(percentile_rank(pr["Score_or_Prob"], peer_pep_scores), 1)
        # For PEP lower is better; report percentile of being <= target (lower = better)
        pr["PEP_Peer_Pct_LowerBetter"] = _round_or_none(percentile_rank(pr["PEP_or_Expect"], peer_pep_peps), 1)

    # Streaming scan of evidence.txt and msms.txt
    evidence_summary: list[dict[str, Any]] = []
    search_tokens = {target_gene} | target_accessions | linked_prot_ids | {p["Peptide_Sequence"] for p in pep_records if len(p["Peptide_Sequence"]) >= 5}
    ev_sample_msms: dict[str, set[str]] = defaultdict(set)
    ev_sample_mbr: dict[str, set[str]] = defaultdict(set)
    ev_msms_samps_by_pep: dict[str, set[str]] = defaultdict(set)
    ev_mbr_samps_by_pep: dict[str, set[str]] = defaultdict(set)
    ev_sample_msms_pep: dict[tuple[str, str], float] = {}
    ev_sample_mbr_pep: dict[tuple[str, str], float] = {}
    ev_min_pep_by_pep: dict[str, float] = {}
    unmapped_ev_rows = 0
    unmapped_ms_rows = 0

    ev_loaded = False
    msms_loaded = False
    score_source_note = ""
    if skip_psm_scan:
        score_source_note = "--skip-psm-scan enabled"
    else:
        ev_file = txt_dir / "evidence.txt"
        ev_loaded = ev_file.exists()
        if ev_loaded:
            ev_hdrs, ev_rows = stream_filter_tsv(
                ev_file,
                search_tokens,
                match_cols=["Sequence", "Proteins", "Leading proteins", "Leading razor protein", "Gene names"],
            )
            ev_by_pep: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in ev_rows:
                matched, _ = row_matches_target(
                    row,
                    [c for c in ("Gene names",) if c in ev_hdrs],
                    [c for c in ("Proteins", "Leading proteins", "Leading razor protein") if c in ev_hdrs],
                    target_gene,
                    target_accessions,
                    pg_id_col="Protein group IDs" if "Protein group IDs" in ev_hdrs else None,
                    linked_pg_ids=linked_pg_ids,
                    extra_prot_ids=linked_prot_ids,
                )
                if not matched:
                    continue
                p_clean = strip_peptide_mods(row.get("Sequence", ""))
                if not p_clean:
                    continue
                ev_by_pep[p_clean].append(row)
                pv = _to_float(row.get("PEP"))
                if pv is not None:
                    ev_min_pep_by_pep[p_clean] = min(ev_min_pep_by_pep[p_clean], pv) if p_clean in ev_min_pep_by_pep else pv
                samp = (
                    extract_mq_value_sample_id(row.get("Experiment", ""), valid_samples)
                    or extract_mq_value_sample_id(row.get("Raw file", ""), valid_samples)
                )
                t_val = str(row.get("Type", "")).upper()
                if samp:
                    is_rev_ev = _is_mq_flag_set(row.get("Reverse", ""))
                    if "MSMS" in t_val or (_to_int(row.get("MS/MS count")) or 0) > 0:
                        ev_sample_msms[samp].add(p_clean)
                        ev_msms_samps_by_pep[p_clean].add(samp)
                        if pv is not None and not is_rev_ev:
                            key = (p_clean, samp)
                            ev_sample_msms_pep[key] = min(ev_sample_msms_pep[key], pv) if key in ev_sample_msms_pep else pv
                    elif "MATCH" in t_val:
                        ev_sample_mbr[samp].add(p_clean)
                        ev_mbr_samps_by_pep[p_clean].add(samp)
                        if pv is not None and not is_rev_ev:
                            key = (p_clean, samp)
                            ev_sample_mbr_pep[key] = min(ev_sample_mbr_pep[key], pv) if key in ev_sample_mbr_pep else pv
                else:
                    unmapped_ev_rows += 1

            for p_clean, rows in sorted(ev_by_pep.items()):
                evidence_summary.append(_summarize_mq_evidence(experiment, engine, p_clean, rows, annot_map=annot_map))

        msms_file = txt_dir / "msms.txt"
        msms_loaded = msms_file.exists()
        if msms_loaded:
            ms_hdrs, ms_rows = stream_filter_tsv(
                msms_file,
                search_tokens,
                match_cols=["Sequence", "Proteins", "Gene names"],
            )
            ms_by_pep: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in ms_rows:
                matched, _ = row_matches_target(
                    row,
                    [c for c in ("Gene names",) if c in ms_hdrs],
                    [c for c in ("Proteins",) if c in ms_hdrs],
                    target_gene,
                    target_accessions,
                    pg_id_col="Protein group IDs" if "Protein group IDs" in ms_hdrs else None,
                    linked_pg_ids=linked_pg_ids,
                    extra_prot_ids=linked_prot_ids,
                )
                if not matched:
                    continue
                p_clean = strip_peptide_mods(row.get("Sequence", ""))
                if not p_clean:
                    continue
                ms_by_pep[p_clean].append(row)
                pv = _to_float(row.get("PEP"))
                if pv is not None:
                    ev_min_pep_by_pep[p_clean] = min(ev_min_pep_by_pep[p_clean], pv) if p_clean in ev_min_pep_by_pep else pv
                samp = (
                    extract_mq_value_sample_id(row.get("Experiment", ""), valid_samples)
                    or extract_mq_value_sample_id(row.get("Raw file", ""), valid_samples)
                )
                if samp:
                    ev_sample_msms[samp].add(p_clean)
                    ev_msms_samps_by_pep[p_clean].add(samp)
                    if pv is not None and not _is_mq_flag_set(row.get("Reverse", "")):
                        key = (p_clean, samp)
                        ev_sample_msms_pep[key] = min(ev_sample_msms_pep[key], pv) if key in ev_sample_msms_pep else pv
                else:
                    unmapped_ms_rows += 1
            for p_clean, rows in sorted(ms_by_pep.items()):
                evidence_summary.append(_summarize_mq_msms(experiment, engine, p_clean, rows, annot_map=annot_map))

        if not ev_loaded and not msms_loaded:
            print(
                f"[WARN] {experiment} MaxQuant: neither evidence.txt nor msms.txt found in {txt_dir}; "
                f"per-sample MS/MS PEP scores are unavailable (direct MS/MS cells will display 'MS/MS'; "
                f"only run-wide best PEP exists in peptides.txt)."
            )
            score_source_note = f"evidence.txt and msms.txt missing in {txt_dir.name}"
        elif not ev_loaded:
            print(
                f"[WARN] {experiment} MaxQuant: evidence.txt not found in {txt_dir}; "
                f"per-sample PEPs rely on msms.txt only."
            )
            score_source_note = f"evidence.txt missing in {txt_dir.name}"

        if unmapped_ev_rows:
            print(
                f"[WARN] {experiment} MaxQuant: failed to map {unmapped_ev_rows} evidence.txt "
                f"target row(s) to sample IDs."
            )
        elif unmapped_ms_rows and not ev_loaded:
            print(
                f"[WARN] {experiment} MaxQuant: failed to map {unmapped_ms_rows} msms.txt "
                f"target row(s) to sample IDs."
            )

    # Merge evidence MS/MS & MBR flags into sample maps
    for s, seqs in ev_sample_msms.items():
        pep_msms_by_samp[s].update(seqs)
        pep_seq_by_samp[s].update(seqs)
    for s, seqs in ev_sample_mbr.items():
        pep_mbr_by_samp[s].update(seqs - pep_msms_by_samp.get(s, set()))
        pep_seq_by_samp[s].update(seqs)

    # Reconcile evidence/msms sample flags and PEP directly into pep_records
    for pr in pep_records:
        seq = pr["Peptide_Sequence"]
        hits = pr["sample_hits"]
        for s in ev_msms_samps_by_pep.get(seq, ()):
            if s in hits:
                hits[s]["msms"] = True
                hits[s]["mbr"] = False
            else:
                hits[s] = {"raw": None, "lfq": None, "msms": True, "mbr": False, "msms_count": 0}
        for s in ev_mbr_samps_by_pep.get(seq, ()):
            if s in hits:
                if not hits[s].get("msms"):
                    hits[s]["mbr"] = True
            else:
                hits[s] = {"raw": None, "lfq": None, "msms": False, "mbr": True, "msms_count": 0}
        for s, h in hits.items():
            h["pep_msms"] = ev_sample_msms_pep.get((seq, s))
            h["pep_mbr"] = ev_sample_mbr_pep.get((seq, s))
            h["prob_msms"] = None
            h["expect_msms"] = None
        if pr.get("PEP_or_Expect") is None and seq in ev_min_pep_by_pep:
            pr["PEP_or_Expect"] = ev_min_pep_by_pep[seq]

    # Reconcile protein-level direct MS/MS flags with peptide-level evidence
    per_sample_state = _build_per_sample_state(
        annot_map,
        prot_lfq_by_samp,
        prot_raw_by_samp,
        prot_msms_flag_by_samp,
        prot_mbr_flag_by_samp,
        prot_msms_cnt_by_samp,
        pep_seq_by_samp,
        pep_msms_by_samp,
        pep_mbr_by_samp,
        pep_raw_by_samp,
    )

    return {
        "experiment": experiment,
        "engine": engine,
        "source_mode": "Raw",
        "source_dir": str(txt_dir),
        "annot_map": annot_map,
        "pg_rows": pg_rows,
        "pep_records": pep_records,
        "evidence_summary": evidence_summary,
        "per_sample_state": per_sample_state,
        "peer_cov_records": peer_cov_records,
        "peer_prot_scores": peer_prot_scores,
        "peer_pep_scores": peer_pep_scores,
        "peer_pep_peps": peer_pep_peps,
        "score_kind": "Andromeda_Score",
        "err_kind": "PEP",
        "score_source_note": score_source_note,
    }


def _summarize_mq_evidence(
    experiment: str,
    engine: str,
    pep_seq: str,
    rows: list[dict[str, str]],
    annot_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    types = [str(r.get("Type", "")).upper() for r in rows]
    n_msms = sum(1 for t, r in zip(types, rows) if "MSMS" in t or (_to_int(r.get("MS/MS count")) or 0) > 0)
    n_mbr = sum(1 for t, r in zip(types, rows) if "MATCH" in t and "MSMS" not in t)
    valid_samples = set(annot_map.keys()) if annot_map else None
    msms_samps: set[str] = set()
    mbr_samps: set[str] = set()
    if annot_map:
        for t, r in zip(types, rows):
            s = (
                extract_mq_value_sample_id(r.get("Experiment", ""), valid_samples)
                or extract_mq_value_sample_id(r.get("Raw file", ""), valid_samples)
            )
            if not s or s in EXCLUDED_SAMPLES or annot_map[s]["is_lb"]:
                continue
            if "MSMS" in t or (_to_int(r.get("MS/MS count")) or 0) > 0:
                msms_samps.add(s)
            elif "MATCH" in t and "MSMS" not in t:
                mbr_samps.add(s)
        mbr_samps -= msms_samps
    scores = [v for r in rows if (v := _to_float(r.get("Score"))) is not None]
    dscores = [v for r in rows if (v := _to_float(r.get("Delta score"))) is not None]
    peps = [v for r in rows if (v := _to_float(r.get("PEP"))) is not None]
    ppms = [abs(v) for r in rows if (v := _to_float(r.get("Mass error [ppm]"))) is not None]
    rt_msms = [v for t, r in zip(types, rows) if "MSMS" in t and (v := _to_float(r.get("Calibrated retention time") or r.get("Retention time"))) is not None]
    rt_mbr = [v for t, r in zip(types, rows) if "MATCH" in t and "MSMS" not in t and (v := _to_float(r.get("Calibrated retention time") or r.get("Retention time"))) is not None]
    im_msms = [v for t, r in zip(types, rows) if "MSMS" in t and (v := _to_float(r.get("Calibrated 1/K0") or r.get("1/K0"))) is not None]
    im_mbr = [v for t, r in zip(types, rows) if "MATCH" in t and "MSMS" not in t and (v := _to_float(r.get("Calibrated 1/K0") or r.get("1/K0"))) is not None]
    mods = Counter(str(r.get("Modifications", "")).strip() for r in rows if str(r.get("Modifications", "")).strip())
    charges = sorted({str(r.get("Charge", "")).strip() for r in rows if str(r.get("Charge", "")).strip()})

    rt_shift = (statistics.median(rt_mbr) - statistics.median(rt_msms)) if (rt_msms and rt_mbr) else None
    im_shift = (statistics.median(im_mbr) - statistics.median(im_msms)) if (im_msms and im_mbr) else None
    return {
        "Experiment": experiment,
        "Engine": engine,
        "Source_Table": "evidence.txt",
        "Peptide_Sequence": pep_seq,
        "N_Records": len(rows),
        "N_Direct_MSMS": n_msms,
        "N_MBR_Matches": n_mbr,
        "N_Unique_Analyzed_MSMS_Samples": len(msms_samps) if annot_map is not None else None,
        "N_Unique_Analyzed_MBR_Only_Samples": len(mbr_samps) if annot_map is not None else None,
        "Charges": ";".join(charges) if charges else "-",
        "Modifications_Top": "; ".join(f"{k}({v})" for k, v in mods.most_common(4)) if mods else "-",
        "Median_Score": _round_or_none(statistics.median(scores), 2) if scores else None,
        "Max_Score": _round_or_none(max(scores), 2) if scores else None,
        "Median_Delta_Score": _round_or_none(statistics.median(dscores), 2) if dscores else None,
        "Min_PEP_or_Expect": min(peps) if peps else None,
        "Median_PEP_or_Expect": statistics.median(peps) if peps else None,
        "Median_Abs_PPM": _round_or_none(statistics.median(ppms), 2) if ppms else None,
        "RT_MSMS_Median": _round_or_none(statistics.median(rt_msms), 2) if rt_msms else None,
        "RT_MBR_Median": _round_or_none(statistics.median(rt_mbr), 2) if rt_mbr else None,
        "RT_MBR_minus_MSMS": _round_or_none(rt_shift, 2),
        "IM_MSMS_Median": _round_or_none(statistics.median(im_msms), 4) if im_msms else None,
        "IM_MBR_Median": _round_or_none(statistics.median(im_mbr), 4) if im_mbr else None,
        "IM_MBR_minus_MSMS": _round_or_none(im_shift, 4),
        "Median_Peak_Cov_Pct": None,
        "Median_Int_Cov_Pct": None,
    }


def _summarize_mq_msms(
    experiment: str,
    engine: str,
    pep_seq: str,
    rows: list[dict[str, str]],
    annot_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    valid_samples = set(annot_map.keys()) if annot_map else None
    msms_samps: set[str] = set()
    if annot_map:
        for r in rows:
            s = (
                extract_mq_value_sample_id(r.get("Experiment", ""), valid_samples)
                or extract_mq_value_sample_id(r.get("Raw file", ""), valid_samples)
            )
            if s and s not in EXCLUDED_SAMPLES and not annot_map[s]["is_lb"]:
                msms_samps.add(s)
    scores = [v for r in rows if (v := _to_float(r.get("Score"))) is not None]
    dscores = [v for r in rows if (v := _to_float(r.get("Delta score"))) is not None]
    peps = [v for r in rows if (v := _to_float(r.get("PEP"))) is not None]
    ppms = [abs(v) for r in rows if (v := _to_float(r.get("Mass error [ppm]"))) is not None]
    peak_cov = [v for r in rows if (v := _to_float(r.get("Peak coverage"))) is not None]
    int_cov = [v for r in rows if (v := _to_float(r.get("Intensity coverage"))) is not None]
    rts = [v for r in rows if (v := _to_float(r.get("Retention time"))) is not None]
    ims = [v for r in rows if (v := _to_float(r.get("1/K0"))) is not None]
    charges = sorted({str(r.get("Charge", "")).strip() for r in rows if str(r.get("Charge", "")).strip()})
    return {
        "Experiment": experiment,
        "Engine": engine,
        "Source_Table": "msms.txt",
        "Peptide_Sequence": pep_seq,
        "N_Records": len(rows),
        "N_Direct_MSMS": len(rows),
        "N_MBR_Matches": 0,
        "N_Unique_Analyzed_MSMS_Samples": len(msms_samps) if annot_map is not None else None,
        "N_Unique_Analyzed_MBR_Only_Samples": 0 if annot_map is not None else None,
        "Charges": ";".join(charges) if charges else "-",
        "Modifications_Top": "-",
        "Median_Score": _round_or_none(statistics.median(scores), 2) if scores else None,
        "Max_Score": _round_or_none(max(scores), 2) if scores else None,
        "Median_Delta_Score": _round_or_none(statistics.median(dscores), 2) if dscores else None,
        "Min_PEP_or_Expect": min(peps) if peps else None,
        "Median_PEP_or_Expect": statistics.median(peps) if peps else None,
        "Median_Abs_PPM": _round_or_none(statistics.median(ppms), 2) if ppms else None,
        "RT_MSMS_Median": _round_or_none(statistics.median(rts), 2) if rts else None,
        "RT_MBR_Median": None,
        "RT_MBR_minus_MSMS": None,
        "IM_MSMS_Median": _round_or_none(statistics.median(ims), 4) if ims else None,
        "IM_MBR_Median": None,
        "IM_MBR_minus_MSMS": None,
        "Median_Peak_Cov_Pct": _round_or_none(statistics.median(peak_cov), 1) if peak_cov else None,
        "Median_Int_Cov_Pct": _round_or_none(statistics.median(int_cov), 1) if int_cov else None,
    }


def parse_raw_fragpipe(
    fp_dir: Path,
    annot_map: dict[str, dict[str, Any]],
    experiment: str,
    engine: str,
    target_gene: str,
    target_accessions: set[str],
    ref_seq: str,
    skip_psm_scan: bool = False,
) -> dict[str, Any]:
    """Parse unfiltered FragPipe combined_protein.tsv, combined_peptide.tsv, combined_ion.tsv, psm.tsv."""
    valid_samples = set(annot_map.keys())
    prot_file = fp_dir / "combined_protein.tsv"
    pep_file = fp_dir / "combined_peptide.tsv"

    pg_rows: list[dict[str, Any]] = []
    linked_prot_ids: set[str] = set()
    peer_prot_probs: list[float] = []
    peer_prot_peps: list[float] = []
    peer_prot_meta: dict[str, tuple[float, float | None, float | None]] = {}  # prot_id -> (len, cov_if_present, liver_mean_log2)

    prot_lfq_by_samp: dict[str, float] = {}
    prot_raw_by_samp: dict[str, float] = {}
    prot_msms_flag_by_samp: dict[str, bool] = {}
    prot_mbr_flag_by_samp: dict[str, bool] = {}
    prot_msms_cnt_by_samp: dict[str, int] = {}

    if prot_file.exists():
        with open(prot_file, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            headers = reader.fieldnames or []
            lfq_cols = {
                s: c for c in headers
                if (s := extract_fp_sample_id(
                    c, "MaxLFQ Intensity",
                    forbidden_suffixes=("Unique MaxLFQ Intensity", "Razor MaxLFQ Intensity"),
                    valid_samples=valid_samples,
                ))
            }
            raw_cols = {
                s: c for c in headers
                if (s := extract_fp_sample_id(
                    c, "Intensity",
                    forbidden_suffixes=("MaxLFQ Intensity", "Unique Intensity", "Razor Intensity"),
                    valid_samples=valid_samples,
                ))
            }
            spec_cols = {
                s: c for c in headers
                if (s := extract_fp_sample_id(
                    c, "Spectral Count",
                    forbidden_suffixes=("Unique Spectral Count", "Total Spectral Count"),
                    forbidden_prefixes=("Combined ",),
                    valid_samples=valid_samples,
                ))
            }
            gene_cols = [c for c in ("Gene",) if c in headers]
            prot_cols = [c for c in ("Protein", "Protein ID", "Entry Name", "Indistinguishable Proteins") if c in headers]

            for row in reader:
                is_cont = _is_fp_contam(row)
                is_rev = _is_fp_decoy(row)
                is_clean = not (is_cont or is_rev)

                liv_lfqs: list[float] = []
                for s, c in lfq_cols.items():
                    if s in EXCLUDED_SAMPLES or annot_map[s]["is_lb"]:
                        continue
                    v = _to_float(row.get(c))
                    if v is not None and v > 0:
                        liv_lfqs.append(math.log2(v))
                liv_mean = sum(liv_lfqs) / len(liv_lfqs) if liv_lfqs else None

                if is_clean and liv_lfqs:
                    pp = _to_float(row.get("Protein Probability"))
                    cp = _to_float(row.get("Combined Total Peptides"))
                    plen = _to_float(row.get("Protein Length"))
                    pcov = _to_float(row.get("Coverage"))
                    if pp is not None:
                        peer_prot_probs.append(pp)
                    if cp is not None:
                        peer_prot_peps.append(cp)
                    if plen is not None and plen > 0:
                        pid_key = normalize_accession(row.get("Protein ID", "") or row.get("Protein", ""))
                        if pid_key:
                            peer_prot_meta[pid_key] = (plen, pcov, liv_mean)

                matched, reason = row_matches_target(
                    row, gene_cols, prot_cols, target_gene, target_accessions
                )
                if not matched:
                    continue

                for pc_name in ("Protein", "Protein ID", "Indistinguishable Proteins"):
                    for tok in _split_tokens(row.get(pc_name, "")):
                        acc = normalize_accession(tok)
                        if acc:
                            linked_prot_ids.add(acc)

                for s, c in lfq_cols.items():
                    v = _to_float(row.get(c))
                    if v is not None and v > 0:
                        prot_lfq_by_samp[s] = max(prot_lfq_by_samp.get(s, 0.0), v)
                for s, c in raw_cols.items():
                    v = _to_float(row.get(c))
                    if v is not None and v > 0:
                        prot_raw_by_samp[s] = max(prot_raw_by_samp.get(s, 0.0), v)
                for s, c in spec_cols.items():
                    cnt = _to_int(row.get(c))
                    if cnt and cnt > 0:
                        prot_msms_cnt_by_samp[s] = max(prot_msms_cnt_by_samp.get(s, 0), cnt)
                        prot_msms_flag_by_samp[s] = True

                n_lfq_liv = len(liv_lfqs)
                n_lfq_lb = sum(
                    1 for s, c in lfq_cols.items()
                    if s not in EXCLUDED_SAMPLES and annot_map[s]["is_lb"]
                    and (_to_float(row.get(c)) or 0.0) > 0
                )
                n_raw_liv = sum(
                    1 for s, c in raw_cols.items()
                    if s not in EXCLUDED_SAMPLES and not annot_map[s]["is_lb"]
                    and (_to_float(row.get(c)) or 0.0) > 0
                )
                n_spec_liv = sum(
                    1 for s, c in spec_cols.items()
                    if s not in EXCLUDED_SAMPLES and not annot_map[s]["is_lb"]
                    and (_to_int(row.get(c)) or 0) > 0
                )

                pg_rows.append({
                    "Experiment": experiment,
                    "Engine": engine,
                    "Source": "Raw_combined_protein.tsv",
                    "Match_Reason": reason,
                    "PG_ID": row.get("Protein ID", ""),
                    "Protein_IDs": row.get("Protein", ""),
                    "Majority_Protein_IDs": row.get("Protein ID", ""),
                    "N_Proteins_in_Group": 1 + len(_split_tokens(row.get("Indistinguishable Proteins", ""))),
                    "Gene_Names": row.get("Gene", ""),
                    "Protein_Names": row.get("Description", ""),
                    "Contaminant_Flag": is_cont,
                    "Reverse_Flag": is_rev,
                    "SiteOnly_Flag": False,
                    "Sequence_Length": _to_int(row.get("Protein Length")),
                    "Mol_Weight_kDa": None,
                    "Total_Peptides": _to_int(row.get("Combined Total Peptides")),
                    "Razor_Unique_Peptides": _to_int(row.get("Combined Total Peptides")),
                    "Unique_Peptides": _to_int(row.get("Combined Unique Spectral Count")),
                    "Engine_Coverage_Pct": _to_float(row.get("Coverage")),
                    "Engine_RazorUnique_Cov_Pct": None,
                    "Engine_Unique_Cov_Pct": None,
                    "Score_or_Prob": _to_float(row.get("Protein Probability")),
                    "Q_Value": None,
                    "Top_Pep_Prob": _to_float(row.get("Top Peptide Probability")),
                    "Total_MSMS_or_SpecCount": _to_int(row.get("Combined Spectral Count") or row.get("Combined Total Spectral Count")),
                    "Unique_SpecCount": _to_int(row.get("Combined Unique Spectral Count")),
                    "N_Liver_LFQ_Pos": n_lfq_liv,
                    "N_LB_LFQ_Pos": n_lfq_lb,
                    "N_Liver_Raw_Pos": n_raw_liv,
                    "N_Liver_Direct_MSMS": n_spec_liv,
                    "N_Liver_MBR_Only": 0,
                    "Mean_Liver_Log2_LFQ": round(liv_mean, 3) if liv_mean is not None else None,
                    "Indistinguishable_Proteins": row.get("Indistinguishable Proteins", "") or "-",
                })

    for r in pg_rows:
        r["Score_Peer_Pct"] = _round_or_none(percentile_rank(r["Score_or_Prob"], peer_prot_probs), 1)
        r["Peptide_Peer_Pct"] = _round_or_none(percentile_rank(_to_float(r["Total_Peptides"]), peer_prot_peps), 1)
        r["Peer_N_Clean_Liver_PGs"] = len(peer_prot_probs)

    # Parse combined_peptide.tsv (also computes peer coverage if protein Coverage col absent!)
    pep_records: list[dict[str, Any]] = []
    peer_pep_probs: list[float] = []
    peer_cov_intervals: dict[str, set[int]] = defaultdict(set)
    pep_seq_by_samp: dict[str, set[str]] = defaultdict(set)
    pep_msms_by_samp: dict[str, set[str]] = defaultdict(set)
    pep_mbr_by_samp: dict[str, set[str]] = defaultdict(set)
    pep_raw_by_samp: dict[str, dict[str, float]] = defaultdict(dict)

    if pep_file.exists():
        with open(pep_file, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            headers = reader.fieldnames or []
            lfq_cols = {
                s: c for c in headers
                if (s := extract_fp_sample_id(
                    c, "MaxLFQ Intensity",
                    forbidden_suffixes=("Unique MaxLFQ Intensity", "Razor MaxLFQ Intensity"),
                    valid_samples=valid_samples,
                ))
            }
            raw_cols = {
                s: c for c in headers
                if (s := extract_fp_sample_id(
                    c, "Intensity",
                    forbidden_suffixes=("MaxLFQ Intensity", "Unique Intensity", "Razor Intensity"),
                    valid_samples=valid_samples,
                ))
            }
            spec_cols = {
                s: c for c in headers
                if (s := extract_fp_sample_id(
                    c, "Spectral Count",
                    forbidden_suffixes=("Unique Spectral Count", "Total Spectral Count"),
                    forbidden_prefixes=("Combined ",),
                    valid_samples=valid_samples,
                ))
            }
            mt_cols = {s: c for c in headers if (s := extract_fp_sample_id(c, "Match Type", valid_samples=valid_samples))}
            prob_col = next(
                (c for c in ("Best Peptide Probability", "Peptide Probability", "Probability") if c in headers),
                None,
            )
            seq_col = next((c for c in ("Peptide Sequence", "Peptide", "Sequence") if c in headers), None)
            gene_cols = [c for c in ("Gene", "Mapped Genes") if c in headers]
            prot_cols = [c for c in ("Protein", "Protein ID", "Entry Name", "Mapped Proteins") if c in headers]

            for row in reader:
                is_cont = _is_fp_contam(row)
                is_rev = _is_fp_decoy(row)
                if not (is_cont or is_rev):
                    if prob_col:
                        pv = _to_float(row.get(prob_col))
                        if pv is not None:
                            peer_pep_probs.append(pv)
                    # Build peer coverage from Start/End when needed
                    pid_key = normalize_accession(row.get("Protein ID", "") or row.get("Protein", ""))
                    if pid_key in peer_prot_meta and peer_prot_meta[pid_key][1] is None:
                        st = _to_int(row.get("Start"))
                        en = _to_int(row.get("End"))
                        if st is not None and en is not None and en >= st:
                            peer_cov_intervals[pid_key].update(range(st, en + 1))

                matched, reason = row_matches_target(
                    row, gene_cols, prot_cols, target_gene, target_accessions,
                    extra_prot_ids=linked_prot_ids,
                )
                if not matched:
                    continue

                seq_raw = row.get(seq_col, "") if seq_col else ""
                seq_clean = strip_peptide_mods(seq_raw)
                ref_map = map_peptide_to_reference(seq_clean, ref_seq)
                mapped_genes = _split_tokens(row.get("Mapped Genes", ""))
                mapped_prots = _split_tokens(row.get("Mapped Proteins", ""))
                is_unique_gene = len(mapped_genes) == 0
                is_unique_prot = len(mapped_prots) == 0

                sample_hits: dict[str, dict[str, Any]] = {}
                for s in valid_samples:
                    raw_v = _to_float(row.get(raw_cols[s])) if s in raw_cols else None
                    lfq_v = _to_float(row.get(lfq_cols[s])) if s in lfq_cols else None
                    sp_cnt = _to_int(row.get(spec_cols[s])) if s in spec_cols else None
                    mt_txt = str(row.get(mt_cols[s], "")) if s in mt_cols else ""
                    is_msms = _is_msms_label_fp(mt_txt) or (sp_cnt is not None and sp_cnt > 0)
                    is_mbr = _is_mbr_label_fp(mt_txt) and not is_msms
                    has_pos = (raw_v is not None and raw_v > 0) or (lfq_v is not None and lfq_v > 0)
                    if has_pos or is_msms or is_mbr:
                        sample_hits[s] = {
                            "raw": raw_v if (raw_v and raw_v > 0) else None,
                            "lfq": lfq_v if (lfq_v and lfq_v > 0) else None,
                            "msms": is_msms,
                            "mbr": is_mbr,
                            "msms_count": sp_cnt or 0,
                        }
                        if seq_clean:
                            pep_seq_by_samp[s].add(seq_clean)
                            if is_msms:
                                pep_msms_by_samp[s].add(seq_clean)
                            elif is_mbr:
                                pep_mbr_by_samp[s].add(seq_clean)
                            if raw_v is not None and raw_v > 0:
                                pep_raw_by_samp[s][seq_clean] = raw_v

                pep_records.append({
                    "Experiment": experiment,
                    "Engine": engine,
                    "Peptide_Sequence": seq_clean,
                    "Match_Reason": reason,
                    "Length": _to_int(row.get("Peptide Length")) or len(seq_clean),
                    "Coords_Ref": ref_map["coords"],
                    "In_Reference": ref_map["in_reference"],
                    "Engine_Start": _to_int(row.get("Start")),
                    "Engine_End": _to_int(row.get("End")),
                    "Tryptic_Status": ref_map["tryptic_status"],
                    "Missed_Cleavages": ref_map["missed_cleavages_ref"],
                    "Proteins": "; ".join([row.get("Protein ID", "") or row.get("Protein", "")] + mapped_prots).strip("; "),
                    "Genes": "; ".join([row.get("Gene", "")] + mapped_genes).strip("; "),
                    "Unique_Group": "yes" if is_unique_gene else "no",
                    "Unique_Protein": "yes" if is_unique_prot else "no",
                    "Contaminant_Flag": is_cont,
                    "Reverse_Flag": is_rev,
                    "Charges": row.get("Charges", ""),
                    "Score_or_Prob": _to_float(row.get(prob_col)) if prob_col else None,
                    "PEP_or_Expect": None,
                    "Total_MSMS_or_Spec": _to_int(row.get("Combined Spectral Count") or row.get("Combined Total Spectral Count")),
                    "sample_hits": sample_hits,
                    "n_cys": seq_clean.count("C"),
                    "n_met": seq_clean.count("M"),
                    "acidic_frac": round((seq_clean.count("D") + seq_clean.count("E")) / len(seq_clean), 3) if seq_clean else 0.0,
                })

    for pr in pep_records:
        pr["Score_Peer_Pct"] = _round_or_none(percentile_rank(pr["Score_or_Prob"], peer_pep_probs), 1)
        pr["PEP_Peer_Pct_LowerBetter"] = None

    # Assemble FragPipe peer coverage distribution
    peer_cov_records: list[tuple[float, float, float | None]] = []
    for pid_key, (plen, pcov, liv_mean) in peer_prot_meta.items():
        if pcov is not None:
            peer_cov_records.append((plen, pcov, liv_mean))
        elif pid_key in peer_cov_intervals and plen > 0:
            cov_pct = min(100.0, 100.0 * len(peer_cov_intervals[pid_key]) / plen)
            peer_cov_records.append((plen, cov_pct, liv_mean))

    # Streaming scan of combined_ion.tsv & per-sample psm.tsv
    evidence_summary: list[dict[str, Any]] = []
    search_tokens = {target_gene} | target_accessions | linked_prot_ids | {p["Peptide_Sequence"] for p in pep_records if len(p["Peptide_Sequence"]) >= 5}
    ion_msms_samps_by_pep: dict[str, set[str]] = defaultdict(set)
    ion_mbr_samps_by_pep: dict[str, set[str]] = defaultdict(set)
    psm_msms_samps_by_pep: dict[str, set[str]] = defaultdict(set)
    psm_max_prob: dict[str, float] = {}
    psm_min_expect: dict[str, float] = {}
    psm_sample_max_prob: dict[tuple[str, str], float] = {}
    psm_sample_min_expect: dict[tuple[str, str], float] = {}
    unmapped_psm_rows = 0

    def _extract_psm_prob(r: dict[str, str]) -> float | None:
        for pcol in (
            "Probability",
            "PeptideProphet Probability",
            "Max Probability",
            "Percolator Probability",
            "Peptide Probability",
        ):
            val = _to_float(r.get(pcol))
            if val is not None:
                return val
        return None

    score_source_note = ""
    if skip_psm_scan:
        score_source_note = "--skip-psm-scan enabled"
    else:
        ion_file = fp_dir / "combined_ion.tsv"
        if ion_file.exists():
            ion_hdrs, ion_rows = stream_filter_tsv(
                ion_file,
                search_tokens,
                match_cols=["Peptide Sequence", "Protein", "Protein ID", "Gene", "Mapped Genes", "Mapped Proteins"],
            )
            mt_ion_cols = {s: c for c in ion_hdrs if (s := extract_fp_sample_id(c, "Match Type", valid_samples=valid_samples))}
            by_pep_ion: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in ion_rows:
                matched, _ = row_matches_target(
                    row,
                    [c for c in ("Gene", "Mapped Genes") if c in ion_hdrs],
                    [c for c in ("Protein", "Protein ID", "Mapped Proteins") if c in ion_hdrs],
                    target_gene, target_accessions, extra_prot_ids=linked_prot_ids,
                )
                if not matched:
                    continue
                p_clean = strip_peptide_mods(row.get("Peptide Sequence", ""))
                if p_clean:
                    by_pep_ion[p_clean].append(row)
                    for s, c in mt_ion_cols.items():
                        mt_txt = str(row.get(c, ""))
                        if _is_msms_label_fp(mt_txt):
                            pep_msms_by_samp[s].add(p_clean)
                            pep_seq_by_samp[s].add(p_clean)
                            ion_msms_samps_by_pep[p_clean].add(s)
                        elif _is_mbr_label_fp(mt_txt):
                            if p_clean not in pep_msms_by_samp.get(s, set()):
                                pep_mbr_by_samp[s].add(p_clean)
                            pep_seq_by_samp[s].add(p_clean)
                            ion_mbr_samps_by_pep[p_clean].add(s)
            for p_clean, rows in sorted(by_pep_ion.items()):
                n_msms = sum(1 for r in rows for c in mt_ion_cols.values() if _is_msms_label_fp(r.get(c, "")))
                n_mbr = sum(1 for r in rows for c in mt_ion_cols.values() if _is_mbr_label_fp(r.get(c, "")) and not _is_msms_label_fp(r.get(c, "")))
                rts = [v for r in rows if (v := _to_float(r.get("Apex Retention Time"))) is not None]
                ims = [v for r in rows if (v := _to_float(r.get("Ion Mobility") or r.get("1/K0"))) is not None]
                charges = sorted({str(r.get("Charge", "")).strip() for r in rows if str(r.get("Charge", "")).strip()})
                evidence_summary.append({
                    "Experiment": experiment,
                    "Engine": engine,
                    "Source_Table": "combined_ion.tsv",
                    "Peptide_Sequence": p_clean,
                    "N_Records": len(rows),
                    "N_Direct_MSMS": n_msms,
                    "N_MBR_Matches": n_mbr,
                    "Charges": ";".join(charges) if charges else "-",
                    "Modifications_Top": ";".join(sorted({r.get("Modified Sequence", "") for r in rows if r.get("Modified Sequence")})[:4]) or "-",
                    "Median_Score": None,
                    "Max_Score": None,
                    "Median_Delta_Score": None,
                    "Min_PEP_or_Expect": None,
                    "Median_PEP_or_Expect": None,
                    "Median_Abs_PPM": None,
                    "RT_MSMS_Median": _round_or_none(statistics.median(rts), 2) if rts else None,
                    "RT_MBR_Median": None,
                    "RT_MBR_minus_MSMS": None,
                    "IM_MSMS_Median": _round_or_none(statistics.median(ims), 4) if ims else None,
                    "IM_MBR_Median": None,
                    "IM_MBR_minus_MSMS": None,
                    "Median_Peak_Cov_Pct": None,
                    "Median_Int_Cov_Pct": None,
                })

        # Per-sample psm.tsv scan
        psm_files = sorted(fp_dir.rglob("psm.tsv"))
        if not psm_files:
            print(
                f"[WARN] {experiment} {_engine_display_name(engine)}: no psm.tsv files found under {fp_dir}; "
                f"per-sample MS/MS Prob scores are unavailable (direct MS/MS cells will display 'MS/MS')."
            )
            score_source_note = f"no psm.tsv files found under {fp_dir.name}"
        psm_by_pep: dict[str, list[dict[str, str]]] = defaultdict(list)
        for pf in psm_files:
            p_hdrs, p_rows = stream_filter_tsv(
                pf,
                search_tokens,
                match_cols=["Peptide", "Protein", "Protein ID", "Entry Name", "Gene", "Mapped Genes", "Mapped Proteins"],
            )
            samp_dir = extract_mq_value_sample_id(pf.parent.name, valid_samples, allow_trailing_num=True)
            for row in p_rows:
                matched, _ = row_matches_target(
                    row,
                    [c for c in ("Gene", "Mapped Genes") if c in p_hdrs],
                    [c for c in ("Protein", "Protein ID", "Entry Name", "Mapped Proteins") if c in p_hdrs],
                    target_gene, target_accessions, extra_prot_ids=linked_prot_ids,
                )
                if not matched:
                    continue
                p_clean = strip_peptide_mods(row.get("Peptide", ""))
                if not p_clean:
                    continue
                psm_by_pep[p_clean].append(row)
                samp = samp_dir or extract_mq_value_sample_id(row.get("Spectrum", ""), valid_samples, allow_trailing_num=False)
                if samp:
                    pep_msms_by_samp[samp].add(p_clean)
                    pep_seq_by_samp[samp].add(p_clean)
                    psm_msms_samps_by_pep[p_clean].add(samp)
                    if not _is_fp_decoy(row):
                        key = (p_clean, samp)
                        if (pv := _extract_psm_prob(row)) is not None:
                            psm_sample_max_prob[key] = max(psm_sample_max_prob[key], pv) if key in psm_sample_max_prob else pv
                        if (ev := _to_float(row.get("Expectation"))) is not None:
                            psm_sample_min_expect[key] = min(psm_sample_min_expect[key], ev) if key in psm_sample_min_expect else ev
                else:
                    unmapped_psm_rows += 1

        if unmapped_psm_rows:
            print(
                f"[WARN] {experiment} {_engine_display_name(engine)}: failed to map {unmapped_psm_rows} "
                f"psm.tsv target row(s) to sample IDs."
            )

        for p_clean, rows in sorted(psm_by_pep.items()):
            hyps = [v for r in rows if (v := _to_float(r.get("Hyperscore"))) is not None]
            dhyps = [
                h - nx for r in rows
                if (h := _to_float(r.get("Hyperscore"))) is not None
                and (nx := _to_float(r.get("Nextscore"))) is not None
            ]
            exps = [v for r in rows if (v := _to_float(r.get("Expectation"))) is not None]
            probs = [v for r in rows if (v := _extract_psm_prob(r)) is not None]
            if probs:
                psm_max_prob[p_clean] = max(probs)
            if exps:
                psm_min_expect[p_clean] = min(exps)
            dmass = [abs(v) for r in rows if (v := _to_float(r.get("Delta Mass"))) is not None]
            rts = [v for r in rows if (v := _to_float(r.get("Retention"))) is not None]
            ims = [v for r in rows if (v := _to_float(r.get("Ion Mobility"))) is not None]
            mods = Counter(str(r.get("Assigned Modifications", "")).strip() for r in rows if str(r.get("Assigned Modifications", "")).strip())
            charges = sorted({str(r.get("Charge", "")).strip() for r in rows if str(r.get("Charge", "")).strip()})
            evidence_summary.append({
                "Experiment": experiment,
                "Engine": engine,
                "Source_Table": "psm.tsv",
                "Peptide_Sequence": p_clean,
                "N_Records": len(rows),
                "N_Direct_MSMS": len(rows),
                "N_MBR_Matches": 0,
                "Charges": ";".join(charges) if charges else "-",
                "Modifications_Top": "; ".join(f"{k}({v})" for k, v in mods.most_common(4)) if mods else "-",
                "Median_Score": _round_or_none(statistics.median(hyps), 2) if hyps else None,
                "Max_Score": _round_or_none(max(hyps), 2) if hyps else None,
                "Median_Delta_Score": _round_or_none(statistics.median(dhyps), 2) if dhyps else None,
                "Min_PEP_or_Expect": min(exps) if exps else None,
                "Median_PEP_or_Expect": statistics.median(probs) if probs else None,
                "Median_Abs_PPM": _round_or_none(statistics.median(dmass), 4) if dmass else None,
                "RT_MSMS_Median": _round_or_none(statistics.median(rts) / 60.0, 2) if rts else None,
                "RT_MBR_Median": None,
                "RT_MBR_minus_MSMS": None,
                "IM_MSMS_Median": _round_or_none(statistics.median(ims), 4) if ims else None,
                "IM_MBR_Median": None,
                "IM_MBR_minus_MSMS": None,
                "Median_Peak_Cov_Pct": None,
                "Median_Int_Cov_Pct": None,
            })

    # Reconcile combined_ion.tsv / psm.tsv sample flags, probability, and expectation into pep_records
    for pr in pep_records:
        seq = pr["Peptide_Sequence"]
        hits = pr["sample_hits"]
        msms_samps = ion_msms_samps_by_pep.get(seq, set()) | psm_msms_samps_by_pep.get(seq, set())
        for s in msms_samps:
            if s in hits:
                hits[s]["msms"] = True
                hits[s]["mbr"] = False
            else:
                hits[s] = {"raw": None, "lfq": None, "msms": True, "mbr": False, "msms_count": 0}
        for s in ion_mbr_samps_by_pep.get(seq, ()):
            if s in hits:
                if not hits[s].get("msms"):
                    hits[s]["mbr"] = True
            else:
                hits[s] = {"raw": None, "lfq": None, "msms": False, "mbr": True, "msms_count": 0}
        for s, h in hits.items():
            h["prob_msms"] = psm_sample_max_prob.get((seq, s))
            h["expect_msms"] = psm_sample_min_expect.get((seq, s))
            h["pep_msms"] = None
            h["pep_mbr"] = None
        if pr.get("Score_or_Prob") is None and seq in psm_max_prob:
            pr["Score_or_Prob"] = round(psm_max_prob[seq], 4)
        if pr.get("PEP_or_Expect") is None and seq in psm_min_expect:
            pr["PEP_or_Expect"] = psm_min_expect[seq]

    # Reconcile MBR/MSMS flags from peptide table to protein level (MS/MS takes precedence)
    for s, msms_seqs in pep_msms_by_samp.items():
        if msms_seqs:
            prot_msms_flag_by_samp[s] = True
            if s in pep_mbr_by_samp:
                pep_mbr_by_samp[s] -= msms_seqs
    for s, mbr_seqs in pep_mbr_by_samp.items():
        if mbr_seqs and not pep_msms_by_samp.get(s):
            prot_mbr_flag_by_samp[s] = True

    per_sample_state = _build_per_sample_state(
        annot_map,
        prot_lfq_by_samp,
        prot_raw_by_samp,
        prot_msms_flag_by_samp,
        prot_mbr_flag_by_samp,
        prot_msms_cnt_by_samp,
        pep_seq_by_samp,
        pep_msms_by_samp,
        pep_mbr_by_samp,
        pep_raw_by_samp,
    )

    return {
        "experiment": experiment,
        "engine": engine,
        "source_mode": "Raw",
        "source_dir": str(fp_dir),
        "annot_map": annot_map,
        "pg_rows": pg_rows,
        "pep_records": pep_records,
        "evidence_summary": evidence_summary,
        "per_sample_state": per_sample_state,
        "peer_cov_records": peer_cov_records,
        "peer_prot_scores": peer_prot_probs,
        "peer_pep_scores": peer_pep_probs,
        "peer_pep_peps": [],
        "score_kind": "Protein_Probability",
        "err_kind": "Expectation",
        "score_source_note": score_source_note,
    }


def _round_or_none(val: float | None, digits: int = 2) -> float | None:
    if val is None or math.isnan(val):
        return None
    return round(val, digits)


def _build_per_sample_state(
    annot_map: dict[str, dict[str, Any]],
    prot_lfq_by_samp: dict[str, float],
    prot_raw_by_samp: dict[str, float],
    prot_msms_flag_by_samp: dict[str, bool],
    prot_mbr_flag_by_samp: dict[str, bool],
    prot_msms_cnt_by_samp: dict[str, int],
    pep_seq_by_samp: dict[str, set[str]],
    pep_msms_by_samp: dict[str, set[str]],
    pep_mbr_by_samp: dict[str, set[str]],
    pep_raw_by_samp: dict[str, dict[str, float]],
) -> dict[str, dict[str, Any]]:
    state: dict[str, dict[str, Any]] = {}
    for s, meta in sorted(annot_map.items(), key=lambda kv: (kv[1]["is_lb"], kv[1]["group"], kv[1]["sample_num"] or 9999, kv[0])):
        lfq = prot_lfq_by_samp.get(s)
        raw = prot_raw_by_samp.get(s)
        all_seqs = sorted(pep_seq_by_samp.get(s, set()))
        msms_seqs = sorted(pep_msms_by_samp.get(s, set()))
        mbr_seqs = sorted(pep_mbr_by_samp.get(s, set()) - set(msms_seqs))
        has_msms = bool(msms_seqs) or bool(prot_msms_flag_by_samp.get(s, False))
        has_mbr_only = (not has_msms) and (bool(mbr_seqs) or bool(prot_mbr_flag_by_samp.get(s, False)))
        raw_vals = list(pep_raw_by_samp.get(s, {}).values())
        if lfq is not None and lfq > 0:
            if has_msms:
                ev_class = "Direct MS/MS + LFQ"
            elif has_mbr_only:
                ev_class = "MBR only + LFQ"
            else:
                ev_class = "LFQ positive (ID type unavailable)"
        elif (raw is not None and raw > 0) or has_msms or has_mbr_only:
            if has_msms:
                ev_class = "Direct MS/MS (LFQ=0)"
            elif has_mbr_only:
                ev_class = "MBR only (LFQ=0)"
            else:
                ev_class = "Raw positive (LFQ=0)"
        else:
            ev_class = "Not detected"

        state[s] = {
            **meta,
            "excluded": s in EXCLUDED_SAMPLES,
            "prot_lfq": lfq,
            "prot_log2_lfq": round(math.log2(lfq), 3) if (lfq and lfq > 0) else None,
            "prot_raw": raw,
            "prot_log2_raw": round(math.log2(raw), 3) if (raw and raw > 0) else None,
            "prot_lfq_pos": bool(lfq and lfq > 0),
            "prot_raw_pos": bool((raw and raw > 0) or (lfq and lfq > 0)),
            "has_direct_msms": has_msms,
            "has_mbr_only": has_mbr_only,
            "prot_msms_count": prot_msms_cnt_by_samp.get(s, 0),
            "n_peps_all": len(all_seqs),
            "n_peps_msms": len(msms_seqs),
            "n_peps_mbr_only": len(mbr_seqs),
            "mean_pep_log2_raw": round(sum(math.log2(v) for v in raw_vals) / len(raw_vals), 3) if raw_vals else None,
            "evidence_class": ev_class,
            "seqs_all": all_seqs,
            "seqs_msms": msms_seqs,
            "seqs_mbr_only": mbr_seqs,
        }
    return state


def parse_pkl_fallback(
    prot_df: Any,
    pep_df: Any,
    annot_map: dict[str, dict[str, Any]],
    experiment: str,
    engine: str,
    target_gene: str,
    target_accessions: set[str],
    ref_seq: str,
) -> dict[str, Any]:
    """Graceful fallback when raw engine directories are missing on disk."""
    q_candidates = ("MaxLFQ Intensity", "Intensity", "Razor" + " Intensity")
    prot_qcol = next((c for c in q_candidates if prot_df is not None and c in prot_df.columns), None)
    pep_qcol = next((c for c in q_candidates if pep_df is not None and c in pep_df.columns), None)
    valid_samples = set(annot_map.keys())

    prot_lfq_by_samp: dict[str, float] = {}
    prot_raw_by_samp: dict[str, float] = {}
    pg_rows: list[dict[str, Any]] = []
    if prot_df is not None and not prot_df.empty and prot_qcol:
        gene_cols = [c for c in ("Gene", "Gene_Annotated") if c in prot_df.columns]
        prot_cols = [c for c in ("Protein", "Protein Group", "Protein_short") if c in prot_df.columns]
        pg_seen: dict[str, dict[str, Any]] = {}
        for _, row in prot_df.iterrows():
            rd = {c: str(row.get(c, "")) for c in set(gene_cols + prot_cols)}
            matched, reason = row_matches_target(rd, gene_cols, prot_cols, target_gene, target_accessions)
            if not matched:
                continue
            s = str(row.get("Sample", "")).strip()
            if s not in valid_samples:
                continue
            v = _to_float(row.get(prot_qcol))
            if v is not None and v > 0:
                prot_lfq_by_samp[s] = max(prot_lfq_by_samp.get(s, 0.0), v)
                prot_raw_by_samp[s] = max(prot_raw_by_samp.get(s, 0.0), v)
            pg_key = str(row.get("Protein Group", row.get("Protein", "")))
            if pg_key not in pg_seen:
                pg_seen[pg_key] = {
                    "Experiment": experiment,
                    "Engine": engine,
                    "Source": "PKL_fallback (MBR/raw/ID-type unavailable)",
                    "Match_Reason": reason,
                    "PG_ID": pg_key,
                    "Protein_IDs": pg_key,
                    "Majority_Protein_IDs": str(row.get("Protein", "")),
                    "N_Proteins_in_Group": None,
                    "Gene_Names": str(row.get("Gene", "")),
                    "Protein_Names": str(row.get("Protein Description", row.get("Protein Name", ""))),
                    "Contaminant_Flag": False,
                    "Reverse_Flag": False,
                    "SiteOnly_Flag": False,
                    "Sequence_Length": len(ref_seq) if ref_seq else None,
                    "Mol_Weight_kDa": None,
                    "Total_Peptides": None,
                    "Razor_Unique_Peptides": None,
                    "Unique_Peptides": None,
                    "Engine_Coverage_Pct": None,
                    "Engine_RazorUnique_Cov_Pct": None,
                    "Engine_Unique_Cov_Pct": None,
                    "Score_or_Prob": _to_float(row.get("Score") if "Score" in prot_df.columns else row.get("Protein Probability")),
                    "Q_Value": _to_float(row.get("Q-value")) if "Q-value" in prot_df.columns else None,
                    "Top_Pep_Prob": None,
                    "Total_MSMS_or_SpecCount": None,
                    "Unique_SpecCount": None,
                    "N_Liver_LFQ_Pos": 0,
                    "N_LB_LFQ_Pos": 0,
                    "N_Liver_Raw_Pos": 0,
                    "N_Liver_Direct_MSMS": 0,
                    "N_Liver_MBR_Only": 0,
                    "Mean_Liver_Log2_LFQ": None,
                    "Indistinguishable_Proteins": "-",
                    "Score_Peer_Pct": None,
                    "Peptide_Peer_Pct": None,
                    "Peer_N_Clean_Liver_PGs": 0,
                }
        liv_vals = [math.log2(v) for s, v in prot_lfq_by_samp.items() if s not in EXCLUDED_SAMPLES and not annot_map[s]["is_lb"]]
        lb_cnt = sum(1 for s in prot_lfq_by_samp if s not in EXCLUDED_SAMPLES and annot_map[s]["is_lb"])
        for rec in pg_seen.values():
            rec["N_Liver_LFQ_Pos"] = len(liv_vals)
            rec["N_LB_LFQ_Pos"] = lb_cnt
            rec["N_Liver_Raw_Pos"] = len(liv_vals)
            rec["Mean_Liver_Log2_LFQ"] = round(sum(liv_vals) / len(liv_vals), 3) if liv_vals else None
        pg_rows = list(pg_seen.values())

    pep_records: list[dict[str, Any]] = []
    pep_seq_by_samp: dict[str, set[str]] = defaultdict(set)
    pep_raw_by_samp: dict[str, dict[str, float]] = defaultdict(dict)
    if pep_df is not None and not pep_df.empty and pep_qcol and "Peptide Sequence" in pep_df.columns:
        gene_cols = [c for c in ("Gene", "Gene_Annotated") if c in pep_df.columns]
        prot_cols = [c for c in ("Protein", "Protein Group", "Protein_short") if c in pep_df.columns]
        by_seq: dict[str, dict[str, Any]] = {}
        for _, row in pep_df.iterrows():
            rd = {c: str(row.get(c, "")) for c in set(gene_cols + prot_cols)}
            matched, reason = row_matches_target(rd, gene_cols, prot_cols, target_gene, target_accessions)
            if not matched:
                continue
            s = str(row.get("Sample", "")).strip()
            seq_clean = strip_peptide_mods(row.get("Peptide Sequence", ""))
            v = _to_float(row.get(pep_qcol))
            if not seq_clean or s not in valid_samples or not (v and v > 0):
                continue
            pep_seq_by_samp[s].add(seq_clean)
            pep_raw_by_samp[s][seq_clean] = v
            if seq_clean not in by_seq:
                ref_map = map_peptide_to_reference(seq_clean, ref_seq)
                by_seq[seq_clean] = {
                    "Experiment": experiment,
                    "Engine": engine,
                    "Peptide_Sequence": seq_clean,
                    "Match_Reason": reason,
                    "Length": len(seq_clean),
                    "Coords_Ref": ref_map["coords"],
                    "In_Reference": ref_map["in_reference"],
                    "Engine_Start": None,
                    "Engine_End": None,
                    "Tryptic_Status": ref_map["tryptic_status"],
                    "Missed_Cleavages": ref_map["missed_cleavages_ref"],
                    "Proteins": str(row.get("Protein Group", row.get("Protein", ""))),
                    "Genes": str(row.get("Gene", "")),
                    "Unique_Group": "unknown",
                    "Unique_Protein": "unknown",
                    "Contaminant_Flag": False,
                    "Reverse_Flag": False,
                    "Charges": "-",
                    "Score_or_Prob": _to_float(row.get("Score") if "Score" in pep_df.columns else row.get("Peptide Probability")),
                    "PEP_or_Expect": _to_float(row.get("PEP")) if "PEP" in pep_df.columns else None,
                    "Total_MSMS_or_Spec": None,
                    "sample_hits": {},
                    "n_cys": seq_clean.count("C"),
                    "n_met": seq_clean.count("M"),
                    "acidic_frac": round((seq_clean.count("D") + seq_clean.count("E")) / len(seq_clean), 3),
                    "Score_Peer_Pct": None,
                    "PEP_Peer_Pct_LowerBetter": None,
                }
            by_seq[seq_clean]["sample_hits"][s] = {
                "raw": v,
                "lfq": v,
                "msms": False,
                "mbr": False,
                "msms_count": 0,
                "pep_msms": None,
                "pep_mbr": None,
                "prob_msms": None,
                "expect_msms": None,
            }
        pep_records = list(by_seq.values())

    per_sample_state = _build_per_sample_state(
        annot_map, prot_lfq_by_samp, prot_raw_by_samp, {}, {}, {},
        pep_seq_by_samp, {}, {}, pep_raw_by_samp,
    )
    return {
        "experiment": experiment,
        "engine": engine,
        "source_mode": "PKL_fallback",
        "source_dir": "cache_master_pipeline",
        "annot_map": annot_map,
        "pg_rows": pg_rows,
        "pep_records": pep_records,
        "evidence_summary": [],
        "per_sample_state": per_sample_state,
        "peer_cov_records": [],
        "peer_prot_scores": [],
        "peer_pep_scores": [],
        "peer_pep_peps": [],
        "score_kind": "Score_or_Prob",
        "err_kind": "PEP",
        "score_source_note": "PKL cache fallback (no raw evidence/psm files)",
    }


# =============================================================================
# 7. COVERAGE, 4-TIER FISHER SENSITIVITY & IP3 PAIRED BACKGROUND STATS
# =============================================================================
def compute_coverage_row(
    ds: dict[str, Any],
    ref_seq: str,
    digest_summary: dict[str, Any],
) -> dict[str, Any]:
    obs_pos = digest_summary.get("observable_positions") or set()
    ref_len = digest_summary.get("ref_len", 0)
    state = ds["per_sample_state"]
    all_seqs: set[str] = set()
    gald_seqs: set[str] = set()
    msms_seqs: set[str] = set()
    for s, st in state.items():
        if st["excluded"]:
            continue
        all_seqs.update(st["seqs_all"])
        msms_seqs.update(st["seqs_msms"])
        if not st["is_lb"] and st["group"] == COHORT_GALD:
            gald_seqs.update(st["seqs_all"])

    # Fall back to global clean peptide inventory if per-sample mapping yielded zero sequences
    if not all_seqs and ds.get("pep_records"):
        all_seqs.update(
            pr["Peptide_Sequence"]
            for pr in ds["pep_records"]
            if pr.get("Peptide_Sequence") and not pr.get("Contaminant_Flag") and not pr.get("Reverse_Flag")
        )

    cov_all = calc_sequence_coverage(sorted(all_seqs), ref_seq, obs_pos)
    cov_gald = calc_sequence_coverage(sorted(gald_seqs), ref_seq, obs_pos)
    cov_msms = calc_sequence_coverage(sorted(msms_seqs), ref_seq, obs_pos)

    # Determine target length & mean liver log2 LFQ for peer matching
    pg_rows = ds["pg_rows"]
    t_len = ref_len if ref_len > 0 else next((r["Sequence_Length"] for r in pg_rows if r.get("Sequence_Length")), None)
    t_lfqs = [st["prot_log2_lfq"] for st in state.values() if not st["excluded"] and not st["is_lb"] and st["prot_log2_lfq"] is not None]
    t_mean_lfq = sum(t_lfqs) / len(t_lfqs) if t_lfqs else None

    # Build size-matched and size+abundance-matched peer coverage distributions
    peer_recs = ds["peer_cov_records"]
    size_covs: list[float] = []
    abund_covs: list[float] = []
    if t_len and peer_recs:
        lo_len = max(1.0, min(t_len * 0.5, t_len - 50.0))
        hi_len = max(t_len * 1.5, t_len + 50.0)
        size_matches = [(l, c, m) for (l, c, m) in peer_recs if lo_len <= l <= hi_len]
        size_covs = [c for (_, c, _) in size_matches]
        if t_mean_lfq is not None:
            size_lfqs = sorted(m for (_, _, m) in size_matches if m is not None)
            t_pct = percentile_rank(t_mean_lfq, size_lfqs)
            if t_pct is not None and size_lfqs:
                lo_l = _percentile_sorted(size_lfqs, max(0.0, t_pct - 15.0))
                hi_l = _percentile_sorted(size_lfqs, min(100.0, t_pct + 15.0))
                abund_covs = [c for (_, c, m) in size_matches if m is not None and lo_l <= m <= hi_l]

    obs_cov_val = cov_all["coverage_pct"]
    if obs_cov_val is None and pg_rows:
        obs_cov_val = next((r["Engine_Coverage_Pct"] for r in pg_rows if r.get("Engine_Coverage_Pct") is not None), None)

    size_stats = dist_summary(size_covs, obs_cov_val)
    abund_stats = dist_summary(abund_covs, obs_cov_val)
    verdict_lbl, detail = evaluate_coverage_expectation(
        obs_cov_val, cov_all["observable_cov_pct"], size_stats, abund_stats, len(all_seqs)
    )

    eng_covs = [r["Engine_Coverage_Pct"] for r in pg_rows if r.get("Engine_Coverage_Pct") is not None]
    return {
        "Experiment": ds["experiment"],
        "Engine": ds["engine"],
        "Source_Mode": ds["source_mode"],
        "Ref_Len_AA": ref_len or "-",
        "Theoretical_Observable_AA_7_50": digest_summary.get("observable_aa_min_max", 0),
        "Theoretical_Observable_Pct_7_50": digest_summary.get("observable_pct_min_max"),
        "N_Unique_Peps_All": len(all_seqs),
        "N_Unique_Peps_Direct_MSMS": len(msms_seqs),
        "N_Unique_Peps_GALD": len(gald_seqs),
        "N_Unmapped_Peps": cov_all["n_unmapped_peps"],
        "Covered_AA_All": cov_all["covered_aa"],
        "Coverage_Pct_All": cov_all["coverage_pct"],
        "Observable_Backbone_Cov_Pct_All": cov_all["observable_cov_pct"],
        "Coverage_Pct_Direct_MSMS": cov_msms["coverage_pct"],
        "Coverage_Pct_GALD": cov_gald["coverage_pct"],
        "Engine_Reported_Cov_Pct": max(eng_covs) if eng_covs else None,
        "SizePeer_N": size_stats["n"],
        "SizePeer_Median_Cov_Pct": _round_or_none(size_stats["median"], 1),
        "SizePeer_P25_Cov_Pct": _round_or_none(size_stats["p25"], 1),
        "SizePeer_P75_Cov_Pct": _round_or_none(size_stats["p75"], 1),
        "SizePeer_PctRank": _round_or_none(size_stats["target_pct"], 1),
        "SizeAbundPeer_N": abund_stats["n"],
        "SizeAbundPeer_Median_Cov_Pct": _round_or_none(abund_stats["median"], 1),
        "SizeAbundPeer_PctRank": _round_or_none(abund_stats["target_pct"], 1),
        "Coverage_Expectation_Class": verdict_lbl,
        "Coverage_Expectation_Detail": detail,
    }


def compute_fisher_and_mbr_rows(ds: dict[str, Any]) -> list[dict[str, Any]]:
    """Run 4-tier Fisher sensitivity analysis + IP3 paired Liver vs LB tests."""
    exp = ds["experiment"]
    eng = ds["engine"]
    is_raw = ds["source_mode"] == "Raw"
    state = ds["per_sample_state"]
    active = [st for st in state.values() if not st["excluded"]]
    liver = [st for st in active if not st["is_lb"]]

    tiers = [
        ("Tier1_Protein_LFQ_gt0", lambda st: st["prot_lfq_pos"]),
        ("Tier2_Protein_RawInt_gt0", lambda st: st["prot_raw_pos"]),
        ("Tier3_Direct_MSMS_Only", lambda st: st["has_direct_msms"]),
        ("Tier4_MultiPeptide_ge2", lambda st: st["n_peps_all"] >= 2),
    ]

    comparisons: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    gald_liv = [st for st in liver if st["group"] == COHORT_GALD]
    norm_liv = [st for st in liver if st["group"] == COHORT_NORMAL]
    sp_liv = [st for st in liver if st["group"] == COHORT_SPOUSE]
    if exp == "IP1":
        comparisons.append(("IP1", gald_liv, norm_liv))
    elif exp == "IP2":
        comparisons.append(("IP2", gald_liv, sp_liv))
    elif exp == "IP3":
        if norm_liv:
            comparisons.append(("IP3_mother", gald_liv, norm_liv))
        if sp_liv:
            comparisons.append(("IP3_spouse", gald_liv, sp_liv))

    rows: list[dict[str, Any]] = []
    for comp_name, case_list, ctrl_list in comparisons:
        n_c = len(case_list)
        n_k = len(ctrl_list)
        if n_c == 0 or n_k == 0:
            continue
        for tier_name, pred in tiers:
            if not is_raw and tier_name in ("Tier2_Protein_RawInt_gt0", "Tier3_Direct_MSMS_Only"):
                rows.append({
                    "Experiment": exp,
                    "Comparison": comp_name,
                    "Engine": eng,
                    "Tier": tier_name,
                    "Test_Type": "Fisher (unavailable in PKL fallback)",
                    "Case_Pos": "-",
                    "Case_N": n_c,
                    "Ctrl_Pos": "-",
                    "Ctrl_N": n_k,
                    "Odds_Ratio": None,
                    "P_OneSided_Greater": None,
                    "P_TwoSided": None,
                    "Case_Direct_MSMS": None,
                    "Case_MBR_Only": None,
                    "Case_MBR_Reliance_Pct": None,
                    "Ctrl_Direct_MSMS": None,
                    "Ctrl_MBR_Only": None,
                    "Ctrl_MBR_Reliance_Pct": None,
                    "Flag": "N/A_PKL_fallback",
                })
                continue
            a = sum(1 for st in case_list if pred(st))
            c = sum(1 for st in ctrl_list if pred(st))
            res = fisher_exact_2x2(a, n_c - a, c, n_k - c)
            c_msms = sum(1 for st in case_list if st["has_direct_msms"]) if is_raw else None
            c_mbr = sum(1 for st in case_list if st["has_mbr_only"]) if is_raw else None
            k_msms = sum(1 for st in ctrl_list if st["has_direct_msms"]) if is_raw else None
            k_mbr = sum(1 for st in ctrl_list if st["has_mbr_only"]) if is_raw else None
            c_rel = (100.0 * c_mbr / (c_msms + c_mbr)) if (is_raw and (c_msms + c_mbr) > 0) else None
            k_rel = (100.0 * k_mbr / (k_msms + k_mbr)) if (is_raw and (k_msms + k_mbr) > 0) else None

            flags = []
            if res["p_greater"] < 0.05:
                flags.append("SIG_p<0.05")
            else:
                flags.append("NS")
            if tier_name == "Tier3_Direct_MSMS_Only" and c_rel is not None and c_rel > 50.0:
                flags.append("MBR_HEAVY(>50%)")
            rows.append({
                "Experiment": exp,
                "Comparison": comp_name,
                "Engine": eng,
                "Tier": tier_name,
                "Test_Type": "Fisher_exact",
                "Case_Pos": a,
                "Case_N": n_c,
                "Ctrl_Pos": c,
                "Ctrl_N": n_k,
                "Odds_Ratio": _round_or_none(res["odds_ratio"], 2) if math.isfinite(res["odds_ratio"]) else res["odds_ratio"],
                "P_OneSided_Greater": res["p_greater"],
                "P_TwoSided": res["p_two_sided"],
                "Case_Direct_MSMS": c_msms,
                "Case_MBR_Only": c_mbr,
                "Case_MBR_Reliance_Pct": _round_or_none(c_rel, 1),
                "Ctrl_Direct_MSMS": k_msms,
                "Ctrl_MBR_Only": k_mbr,
                "Ctrl_MBR_Reliance_Pct": _round_or_none(k_rel, 1),
                "Flag": ";".join(flags),
            })

    # IP3 paired Liver vs LB McNemar/binomial test
    if exp == "IP3":
        by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for st in active:
            if st["pair_key"]:
                by_pair[st["pair_key"]]["lb" if st["is_lb"] else "liv"] = st
        paired_gald = [p for p in by_pair.values() if "liv" in p and "lb" in p and p["liv"]["group"] == COHORT_GALD]
        paired_non = [p for p in by_pair.values() if "liv" in p and "lb" in p and p["liv"]["group"] != COHORT_GALD]
        for label, plist in (("IP3_Paired_GALD_Liv_vs_LB", paired_gald), ("IP3_Paired_NonGALD_Liv_vs_LB", paired_non)):
            for tier_name, pred in tiers:
                if not is_raw and tier_name in ("Tier2_Protein_RawInt_gt0", "Tier3_Direct_MSMS_Only"):
                    continue
                liv_only = sum(1 for p in plist if pred(p["liv"]) and not pred(p["lb"]))
                lb_only = sum(1 for p in plist if pred(p["lb"]) and not pred(p["liv"]))
                liv_tot = sum(1 for p in plist if pred(p["liv"]))
                lb_tot = sum(1 for p in plist if pred(p["lb"]))
                p_mc = exact_mcnemar_binomial(liv_only, lb_only)
                rows.append({
                    "Experiment": exp,
                    "Comparison": label,
                    "Engine": eng,
                    "Tier": tier_name,
                    "Test_Type": "Exact_McNemar_Binomial",
                    "Case_Pos": liv_tot,
                    "Case_N": len(plist),
                    "Ctrl_Pos": lb_tot,
                    "Ctrl_N": len(plist),
                    "Odds_Ratio": None,
                    "P_OneSided_Greater": None,
                    "P_TwoSided": p_mc,
                    "Case_Direct_MSMS": sum(1 for p in plist if p["liv"]["has_direct_msms"]) if is_raw else None,
                    "Case_MBR_Only": sum(1 for p in plist if p["liv"]["has_mbr_only"]) if is_raw else None,
                    "Case_MBR_Reliance_Pct": None,
                    "Ctrl_Direct_MSMS": sum(1 for p in plist if p["lb"]["has_direct_msms"]) if is_raw else None,
                    "Ctrl_MBR_Only": sum(1 for p in plist if p["lb"]["has_mbr_only"]) if is_raw else None,
                    "Ctrl_MBR_Reliance_Pct": None,
                    "Flag": f"discordant={liv_only}liv:{lb_only}lb" + (";SIG_p<0.05" if p_mc < 0.05 else ";NS"),
                })
    return rows


# =============================================================================
# 8. 7-PILLAR OBJECTIVE SCORECARD & TWO-PART VERDICT ENGINE
# =============================================================================
def evaluate_forensic_scorecard(
    pg_rows: list[dict[str, Any]],
    cov_rows: list[dict[str, Any]],
    pep_rows: list[dict[str, Any]],
    ev_rows: list[dict[str, Any]],
    fisher_rows: list[dict[str, Any]],
    datasets: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """
    Hypothesis-neutral 7-pillar rubric producing an explicit quantitative
    scorecard plus a two-part verdict:
      - Part A: Protein Detection Validity
      - Part B: GALD Enrichment Validity
    """
    def _grade(pillar: str, status: str, evidence: str, interpretation: str) -> dict[str, Any]:
        return {
            "Pillar": pillar,
            "Status": status,
            "Quantitative_Evidence": evidence,
            "Interpretation": interpretation,
        }

    scorecard: list[dict[str, Any]] = []
    any_detected = any(r.get("N_Unique_Peps_All", 0) > 0 for r in cov_rows) or any(r.get("N_Liver_LFQ_Pos", 0) > 0 for r in pg_rows)
    if not any_detected:
        for p in (
            "P1_Engine_ID_Scores", "P2_MultiPeptide_Proteotypicity",
            "P3_Sequence_Coverage_Expectation", "P4_Direct_MSMS_vs_MBR_Integrity",
            "P5_Cross_Engine_Concordance", "P6_GALD_Enrichment_Robustness",
            "P7_IP3_Negative_Control_Specificity",
        ):
            scorecard.append(_grade(p, "N/A", "No detections in any dataset", "Target not detected."))
        return scorecard, {
            "detection_verdict": "NOT DETECTED",
            "enrichment_verdict": "NOT GALD-ENRICHED",
            "summary_reason": "Zero protein-group and peptide detections across all loaded runs and engines.",
        }

    # --- P1: Engine identification scores ---
    mq_qvals = [r["Q_Value"] for r in pg_rows if "MaxQuant" in r["Engine"] and r.get("Q_Value") is not None]
    fp_probs = [r["Score_or_Prob"] for r in pg_rows if "FragPipe" in r["Engine"] and r.get("Score_or_Prob") is not None]
    mq_peps = [r["PEP_or_Expect"] for r in pep_rows if "MaxQuant" in r["Engine"] and r.get("PEP_or_Expect") is not None]
    fp_pprobs = [r["Score_or_Prob"] for r in pep_rows if "FragPipe" in r["Engine"] and r.get("Score_or_Prob") is not None]
    if not fp_pprobs:
        fp_pprobs = [r["Top_Pep_Prob"] for r in pg_rows if "FragPipe" in r["Engine"] and r.get("Top_Pep_Prob") is not None]
    if not fp_pprobs:
        fp_pprobs = [
            r["Median_PEP_or_Expect"] for r in ev_rows
            if "FragPipe" in r["Engine"] and r.get("Source_Table") == "psm.tsv"
            and r.get("Median_PEP_or_Expect") is not None
        ]
    best_mq_q = min(mq_qvals) if mq_qvals else None
    best_fp_p = max(fp_probs) if fp_probs else None
    best_mq_pep = min(mq_peps) if mq_peps else None
    best_fp_pprob = max(fp_pprobs) if fp_pprobs else None

    p1_ev = (
        f"MQ min Q-val={_fmt(best_mq_q, 4)}, best pep PEP={_fmt(best_mq_pep, 4)}; "
        f"FP max ProtProb={_fmt(best_fp_p, 4)}, best PepProb={_fmt(best_fp_pprob, 4)}"
    )
    strong_mq = (best_mq_q is not None and best_mq_q <= 0.01) and (best_mq_pep is not None and best_mq_pep <= 0.01)
    strong_fp = (best_fp_p is not None and best_fp_p >= 0.99) or (best_fp_pprob is not None and best_fp_pprob >= 0.95)
    weak_only = (
        (best_mq_q is not None and best_mq_q > 0.05) and not strong_fp
    ) or (
        (best_fp_p is not None and best_fp_p < 0.80) and not strong_mq
    )
    if strong_mq or strong_fp:
        p1_st = "PASS"
        p1_int = "High-confidence engine identification scores pass strict thresholds."
    elif weak_only:
        p1_st = "FAIL"
        p1_int = "Borderline or poor protein/peptide probability scores."
    else:
        p1_st = "MIXED"
        p1_int = "Partial score support or score columns unavailable in fallback mode."
    scorecard.append(_grade("P1_Engine_ID_Scores", p1_st, p1_ev, p1_int))

    # --- P2: Multi-peptide & proteotypicity ---
    clean_pg = [r for r in pg_rows if not r.get("Contaminant_Flag") and not r.get("Reverse_Flag") and not r.get("SiteOnly_Flag")]
    flagged_pg = [r for r in pg_rows if r.get("Contaminant_Flag") or r.get("Reverse_Flag") or r.get("SiteOnly_Flag")]
    unique_seqs_all = sorted({r["Peptide_Sequence"] for r in pep_rows if not r.get("Contaminant_Flag") and not r.get("Reverse_Flag")})
    proteotypic_seqs = sorted({
        r["Peptide_Sequence"] for r in pep_rows
        if str(r.get("Unique_Group", "")).lower() in {"yes", "true", "1"}
        or str(r.get("Unique_Protein", "")).lower() in {"yes", "true", "1"}
    })
    max_peps_single_run = max((r.get("N_Unique_Peps_All", 0) for r in cov_rows), default=0)
    n_unmapped = sum(r.get("N_Unmapped_Peps", 0) for r in cov_rows)
    p2_ev = (
        f"{len(unique_seqs_all)} unique clean peptides overall (max {max_peps_single_run}/run); "
        f"{len(proteotypic_seqs)} proteotypic; {len(flagged_pg)} flagged PG rows; {n_unmapped} unmapped peps"
    )
    if flagged_pg and not clean_pg:
        p2_st, p2_int = "FAIL", "Only flagged (contaminant/reverse/site-only) protein-group rows matched."
    elif len(unique_seqs_all) >= 2 and (len(proteotypic_seqs) >= 1 or max_peps_single_run >= 2) and not flagged_pg:
        p2_st, p2_int = "PASS", "Multiple clean peptides support canonical target assignment."
    elif len(unique_seqs_all) == 1:
        p2_st, p2_int = "FAIL", "Single-peptide detection only ('one-hit wonder' risk)."
    else:
        p2_st, p2_int = "MIXED", "Mixed proteotypicity, mapping ambiguity, or contaminant/site flag alongside clean row."
    scorecard.append(_grade("P2_MultiPeptide_Proteotypicity", p2_st, p2_ev, p2_int))

    # --- P3: Sequence coverage expectation ---
    cov_classes = [r.get("Coverage_Expectation_Class", "") for r in cov_rows if r.get("N_Unique_Peps_All", 0) > 0]
    cov_vals = [r["Coverage_Pct_All"] for r in cov_rows if r.get("Coverage_Pct_All") is not None]
    best_cov = max(cov_vals) if cov_vals else None
    n_above_or_within = sum(1 for c in cov_classes if c.startswith("Above") or c.startswith("Within") or "consistent with abundance" in c)
    n_below_both = sum(1 for c in cov_classes if c.startswith("Below both"))
    p3_ev = f"Max coverage={_fmt(best_cov, 1)}%; {n_above_or_within}/{len(cov_classes)} run-engines within/above expectation, {n_below_both} below both size+abund peers"
    if not cov_classes:
        p3_st, p3_int = "N/A", "Coverage not calculable without reference sequence."
    elif all("Insufficient peers" in c for c in cov_classes):
        p3_st, p3_int = "MIXED", f"Observed max coverage {_fmt(best_cov, 1)}%; peer distribution unavailable (fallback mode)."
    elif n_above_or_within > 0 and n_below_both == 0:
        p3_st, p3_int = "PASS", "Coverage meets or exceeds empirical size/abundance-matched expectations."
    elif n_above_or_within > 0:
        p3_st, p3_int = "MIXED", "Coverage meets expectations in some runs/engines but falls short in others."
    else:
        p3_st, p3_int = "FAIL", "Coverage is below both size- and abundance-matched peer expectations."
    scorecard.append(_grade("P3_Sequence_Coverage_Expectation", p3_st, p3_ev, p3_int))

    # --- P4: Direct MS/MS vs MBR integrity ---
    raw_ds = [d for d in datasets if d["source_mode"] == "Raw"]
    if not raw_ds:
        scorecard.append(_grade(
            "P4_Direct_MSMS_vs_MBR_Integrity", "N/A",
            "Raw engine files not found (PKL fallback mode)",
            "Direct MS/MS vs. MBR attribution cannot be audited from cached tables alone.",
        ))
    else:
        tot_msms_samps = sum(
            1 for d in raw_ds for st in d["per_sample_state"].values()
            if not st["excluded"] and not st["is_lb"] and st["has_direct_msms"]
        )
        tot_mbr_only = sum(
            1 for d in raw_ds for st in d["per_sample_state"].values()
            if not st["excluded"] and not st["is_lb"] and st["has_mbr_only"]
        )
        mbr_frac = (100.0 * tot_mbr_only / (tot_msms_samps + tot_mbr_only)) if (tot_msms_samps + tot_mbr_only) > 0 else 0.0
        rt_shifts = [abs(r["RT_MBR_minus_MSMS"]) for r in ev_rows if r.get("RT_MBR_minus_MSMS") is not None]
        im_shifts = [abs(r["IM_MBR_minus_MSMS"]) for r in ev_rows if r.get("IM_MBR_minus_MSMS") is not None]
        max_rt_shift = max(rt_shifts) if rt_shifts else None
        max_im_shift = max(im_shifts) if im_shifts else None
        p4_ev = (
            f"{tot_msms_samps} liver sample-engine detections with direct MS/MS, "
            f"{tot_mbr_only} MBR-only ({mbr_frac:.1f}% MBR reliance); "
            f"max |RT shift|={_fmt(max_rt_shift, 2)} min, max |1/K0 shift|={_fmt(max_im_shift, 4)}"
        )
        if tot_msms_samps == 0 and tot_mbr_only > 0:
            p4_st, p4_int = "FAIL", "All detections are MBR-only transfers with zero direct MS/MS spectra."
        elif mbr_frac > 60.0 or (max_rt_shift is not None and max_rt_shift > 0.7) or (max_im_shift is not None and max_im_shift > 0.05):
            p4_st, p4_int = "MIXED", "Heavy MBR reliance or RT/ion-mobility shift warrants caution."
        elif tot_msms_samps >= 3:
            p4_st, p4_int = "PASS", "Multiple direct MS/MS spectra independently confirm target peptides."
        else:
            p4_st, p4_int = "MIXED", "Low absolute number of direct MS/MS-confirmed detections."
        scorecard.append(_grade("P4_Direct_MSMS_vs_MBR_Integrity", p4_st, p4_ev, p4_int))

    # --- P5: Cross-engine concordance ---
    mq_peps_set = {r["Peptide_Sequence"] for r in pep_rows if "MaxQuant" in r["Engine"]}
    fp_peps_set = {r["Peptide_Sequence"] for r in pep_rows if "FragPipe" in r["Engine"]}
    shared_peps = sorted(mq_peps_set & fp_peps_set)
    p5_ev = f"MQ={len(mq_peps_set)} unique peps, FP={len(fp_peps_set)} unique peps, Shared={len(shared_peps)}" + (f" ({', '.join(shared_peps[:5])})" if shared_peps else "")
    if len(shared_peps) >= 2:
        p5_st, p5_int = "PASS", "Both independent search engines recover multiple identical peptides."
    elif len(shared_peps) == 1:
        p5_st, p5_int = "MIXED", "Single overlapping peptide detected across both engines."
    elif mq_peps_set and fp_peps_set:
        p5_st, p5_int = "MIXED", "Both engines detect target peptides, but completely disjoint sequences."
    else:
        p5_st, p5_int = "FAIL", "Target detected in only one search engine (zero cross-engine peptide overlap)."
    scorecard.append(_grade("P5_Cross_Engine_Concordance", p5_st, p5_ev, p5_int))

    # --- P6: GALD enrichment robustness (4-tier Fisher survival & engine concordance) ---
    def _sig_runs(eng_substr: str, tier_name: str) -> set[str]:
        runs = set()
        for r in fisher_rows:
            if r["Test_Type"] != "Fisher_exact" or r["Tier"] != tier_name:
                continue
            if eng_substr in r["Engine"] and r["P_OneSided_Greater"] is not None and r["P_OneSided_Greater"] < 0.05:
                runs.add(r["Experiment"])  # R6 counts as 1 independent run!
        return runs

    mq_t1 = _sig_runs("MaxQuant", "Tier1_Protein_LFQ_gt0")
    mq_t2 = _sig_runs("MaxQuant", "Tier2_Protein_RawInt_gt0")
    mq_t3 = _sig_runs("MaxQuant", "Tier3_Direct_MSMS_Only")
    fp_t1 = _sig_runs("FragPipe_MBR", "Tier1_Protein_LFQ_gt0")
    fp_t2 = _sig_runs("FragPipe_MBR", "Tier2_Protein_RawInt_gt0")
    fp_t3 = _sig_runs("FragPipe_MBR", "Tier3_Direct_MSMS_Only")

    # Detect specific root causes of engine discrepancy
    discrepancy_reasons: list[str] = []
    if len(mq_t1) >= 2 and len(fp_t1) == 0:
        # Check if FP detects target broadly in controls (constitutive / non-enriched)
        fp_ctrl_rates = [
            r["Ctrl_Pos"] / r["Ctrl_N"] for r in fisher_rows
            if r["Engine"] == "FragPipe_MBR" and r["Test_Type"] == "Fisher_exact"
            and r["Tier"] == "Tier1_Protein_LFQ_gt0" and isinstance(r["Ctrl_Pos"], int) and r["Ctrl_N"] > 0
        ]
        if fp_ctrl_rates and max(fp_ctrl_rates) >= 0.4:
            discrepancy_reasons.append(f"FragPipe detects target widely in controls (up to {100*max(fp_ctrl_rates):.0f}%)")
        if raw_ds and len(mq_t2) < len(mq_t1):
            discrepancy_reasons.append("MQ enrichment weakens/vanishes using raw intensity (LFQ-dropout in controls)")
        if raw_ds and len(mq_t3) < len(mq_t1):
            discrepancy_reasons.append("MQ enrichment weakens/vanishes under direct MS/MS only (MBR-driven)")
    elif len(fp_t1) >= 2 and len(mq_t1) == 0:
        mq_ctrl_rates = [
            r["Ctrl_Pos"] / r["Ctrl_N"] for r in fisher_rows
            if "MaxQuant" in r["Engine"] and r["Test_Type"] == "Fisher_exact"
            and r["Tier"] == "Tier1_Protein_LFQ_gt0" and isinstance(r["Ctrl_Pos"], int) and r["Ctrl_N"] > 0
        ]
        if mq_ctrl_rates and max(mq_ctrl_rates) >= 0.4:
            discrepancy_reasons.append(f"MaxQuant detects target widely in controls (up to {100*max(mq_ctrl_rates):.0f}%)")
        if raw_ds and len(fp_t2) < len(fp_t1):
            discrepancy_reasons.append("FP enrichment weakens/vanishes using raw intensity (LFQ-dropout in controls)")
        if raw_ds and len(fp_t3) < len(fp_t1):
            discrepancy_reasons.append("FP enrichment weakens/vanishes under direct MS/MS only (MBR-driven)")

    p6_ev = (
        f"Sig runs (p<0.05, R6=1 run) — MQ: T1(LFQ)={sorted(mq_t1)}, T2(Raw)={sorted(mq_t2)}, T3(MS/MS)={sorted(mq_t3)}; "
        f"FP_MBR: T1(LFQ)={sorted(fp_t1)}, T2(Raw)={sorted(fp_t2)}, T3(MS/MS)={sorted(fp_t3)}"
    )
    if len(mq_t3) >= 2 and len(fp_t3) >= 2:
        p6_st, p6_int = "PASS", "Enrichment replicates across >=2 runs in BOTH engines even under direct MS/MS only."
    elif (len(mq_t1) >= 2 and len(fp_t1) >= 2):
        p6_st, p6_int = "PASS", "Enrichment replicates across >=2 runs in both engines at LFQ level (check raw/MS/MS tiers)."
    elif len(mq_t1) >= 2 or len(fp_t1) >= 2:
        reason_txt = "; ".join(discrepancy_reasons) if discrepancy_reasons else "Single-engine enrichment only."
        p6_st, p6_int = "MIXED", f"Engine-discordant enrichment: {reason_txt}"
    else:
        p6_st, p6_int = "FAIL", "GALD enrichment does not replicate across >=2 independent runs in either engine."
    scorecard.append(_grade("P6_GALD_Enrichment_Robustness", p6_st, p6_ev, p6_int))

    # --- P7: IP3 negative control (LB) specificity ---
    lb_rows = [
        r for r in fisher_rows
        if r["Comparison"].startswith("IP3_Paired_") and r["Tier"] in ("Tier1_Protein_LFQ_gt0", "Tier3_Direct_MSMS_Only")
    ]
    if not lb_rows:
        scorecard.append(_grade(
            "P7_IP3_Negative_Control_Specificity", "N/A",
            "No IP3 paired Liver vs LB data available", "IP3 negative control check skipped."
        ))
    else:
        max_lb_det = max((r["Ctrl_Pos"] for r in lb_rows if isinstance(r["Ctrl_Pos"], int)), default=0)
        gald_lb_sig = any(
            r["Comparison"] == "IP3_Paired_GALD_Liv_vs_LB" and r["P_TwoSided"] is not None and r["P_TwoSided"] < 0.05
            and isinstance(r["Case_Pos"], int) and r["Case_Pos"] > r["Ctrl_Pos"]
            for r in lb_rows
        )
        p7_ev = f"Max LB detections across IP3 paired rows={max_lb_det}; GALD Liver>LB sig (p<0.05)={gald_lb_sig}"
        if max_lb_det == 0 and gald_lb_sig:
            p7_st, p7_int = "PASS", "Absent from all paired lysis-buffer controls and enriched in GALD liver lysate."
        elif max_lb_det == 0:
            p7_st, p7_int = "MIXED", "Absent from paired lysis-buffer controls, but liver-vs-LB count is underpowered (NS)."
        elif max_lb_det <= 2 and gald_lb_sig:
            p7_st, p7_int = "MIXED", "Minimal LB carryover (<=2 controls) with liver enrichment."
        else:
            p7_st, p7_int = "FAIL", "Frequent lysis-buffer detection suggests background/carryover."
        scorecard.append(_grade("P7_IP3_Negative_Control_Specificity", p7_st, p7_ev, p7_int))

    # --- Assemble Two-Part Objective Verdict ---
    det_map = {r["Pillar"]: r["Status"] for r in scorecard}
    det_pass = sum(1 for k in ("P1_Engine_ID_Scores", "P2_MultiPeptide_Proteotypicity", "P3_Sequence_Coverage_Expectation", "P4_Direct_MSMS_vs_MBR_Integrity", "P5_Cross_Engine_Concordance") if det_map.get(k) == "PASS")
    det_fail = sum(1 for k in ("P1_Engine_ID_Scores", "P2_MultiPeptide_Proteotypicity", "P3_Sequence_Coverage_Expectation", "P4_Direct_MSMS_vs_MBR_Integrity", "P5_Cross_Engine_Concordance") if det_map.get(k) == "FAIL")

    if det_map.get("P4_Direct_MSMS_vs_MBR_Integrity") == "FAIL" or (det_map.get("P2_MultiPeptide_Proteotypicity") == "FAIL" and det_fail >= 2):
        det_verdict = "LOW-CONFIDENCE OR ARTIFACT"
    elif det_pass >= 3 and det_fail == 0:
        det_verdict = "CONFIRMED PRESENT"
    elif det_pass >= 2 and det_fail <= 1:
        det_verdict = "MODERATE / PARTIAL EVIDENCE"
    else:
        det_verdict = "LOW-CONFIDENCE OR ARTIFACT"

    if det_map.get("P6_GALD_Enrichment_Robustness") == "PASS":
        enr_verdict = "ROBUST GALD ENRICHMENT"
    elif det_map.get("P6_GALD_Enrichment_Robustness") == "MIXED":
        if discrepancy_reasons:
            enr_verdict = "FRAGILE OR ENGINE-DISCORDANT (" + "; ".join(discrepancy_reasons) + ")"
        else:
            enr_verdict = "FRAGILE OR ENGINE-DISCORDANT"
    else:
        enr_verdict = "NOT GALD-ENRICHED"

    summary_reason = (
        f"Detection={det_pass} PASS / {det_fail} FAIL across P1-P5; "
        f"Enrichment P6={det_map.get('P6_GALD_Enrichment_Robustness')}; "
        f"IP3 LB P7={det_map.get('P7_IP3_Negative_Control_Specificity')}."
    )
    return scorecard, {
        "detection_verdict": det_verdict,
        "enrichment_verdict": enr_verdict,
        "summary_reason": summary_reason,
    }


# =============================================================================
# 9. TSV WRITER, MARKDOWN FORENSIC REPORT & DIAGNOSTIC FIGURE
# =============================================================================
def write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    if not rows:
        cols = columns or []
        with open(path, "w", encoding="utf-8", newline="") as fh:
            if cols:
                fh.write("\t".join(cols) + "\n")
        return
    cols = columns or list(dict.fromkeys(k for r in rows for k in r.keys()))
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            out_r = {}
            for c in cols:
                v = r.get(c)
                if v is None:
                    out_r[c] = ""
                elif isinstance(v, float):
                    if math.isnan(v) or math.isinf(v):
                        out_r[c] = ""
                    elif 0 < abs(v) < 1e-4:
                        out_r[c] = f"{v:.3e}"
                    else:
                        out_r[c] = f"{v:.6g}"
                else:
                    out_r[c] = v
            writer.writerow(out_r)


def _md_table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    if not rows:
        return "_No entries._\n"
    hdr = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = []
    for r in rows:
        body.append("| " + " | ".join(_fmt(r.get(c), 4 if "P_" in c or "PEP" in c or "Q_" in c or "Prob" in c else 2) for c in cols) + " |")
    return "\n".join([hdr, sep] + body) + "\n"


def render_markdown_report(
    out_path: Path,
    target_gene: str,
    ref_acc: str,
    ref_source: str,
    digest_summary: dict[str, Any],
    datasets: list[dict[str, Any]],
    pg_rows: list[dict[str, Any]],
    cov_rows: list[dict[str, Any]],
    pep_rows: list[dict[str, Any]],
    ev_rows: list[dict[str, Any]],
    fisher_rows: list[dict[str, Any]],
    excluded_hits: list[dict[str, Any]],
    scorecard: list[dict[str, Any]],
    verdict: dict[str, str],
) -> str:
    lines: list[str] = []
    lines.append(f"# Forensic Peptide-Level Validation Report: `{target_gene}`")
    lines.append("")
    lines.append("## Executive Two-Part Verdict")
    lines.append("")
    lines.append(f"- **Part A — Protein Detection Validity:** **{verdict['detection_verdict']}**")
    lines.append(f"- **Part B — GALD Enrichment Validity:** **{verdict['enrichment_verdict']}**")
    lines.append(f"- **Evidence Summary:** {verdict['summary_reason']}")
    lines.append(f"- **Reference Sequence:** `{ref_acc or 'N/A'}` ({digest_summary.get('ref_len', 0)} aa; source: {ref_source})")
    if digest_summary.get("ref_len", 0) > 0:
        lines.append(
            f"- **Theoretical Tryptic Ceiling (0 missed cleavages, 7-50 aa):** "
            f"{digest_summary['n_observable_min_max']} peptides covering "
            f"{digest_summary['observable_aa_min_max']}/{digest_summary['ref_len']} aa "
            f"(**{digest_summary['observable_pct_min_max']:.1f}%**; "
            f"strict 7-30 aa: {digest_summary['observable_pct_7_30']:.1f}%)"
        )
    lines.append("")

    # Data sources
    lines.append("## Data Sources Audited")
    lines.append("")
    ds_tbl = [
        {"Experiment": d["experiment"], "Engine": d["engine"], "Source_Mode": d["source_mode"], "Path": d["source_dir"]}
        for d in datasets
    ]
    lines.append(_md_table(ds_tbl, ["Experiment", "Engine", "Source_Mode", "Path"]))

    # Scorecard
    lines.append("## 7-Pillar Forensic Scorecard")
    lines.append("")
    lines.append(_md_table(scorecard, ["Pillar", "Status", "Quantitative_Evidence", "Interpretation"]))

    # Protein groups
    lines.append("## 1. Protein-Group Membership, Flags & Engine Scores")
    lines.append("")
    lines.append(_md_table(pg_rows, [
        "Experiment", "Engine", "PG_ID", "Gene_Names", "N_Proteins_in_Group",
        "Contaminant_Flag", "Reverse_Flag", "SiteOnly_Flag",
        "Razor_Unique_Peptides", "Score_or_Prob", "Q_Value", "Score_Peer_Pct",
        "N_Liver_LFQ_Pos", "N_Liver_Raw_Pos", "N_Liver_Direct_MSMS", "N_Liver_MBR_Only", "N_LB_LFQ_Pos",
    ]))

    # Coverage
    lines.append("## 2. Sequence Coverage vs. Theoretical & Empirical Peer Expectations")
    lines.append("")
    lines.append(_md_table(cov_rows, [
        "Experiment", "Engine", "N_Unique_Peps_All", "N_Unique_Peps_Direct_MSMS",
        "Coverage_Pct_All", "Observable_Backbone_Cov_Pct_All", "Coverage_Pct_Direct_MSMS",
        "SizePeer_Median_Cov_Pct", "SizePeer_PctRank", "SizeAbundPeer_Median_Cov_Pct",
        "Coverage_Expectation_Class",
    ]))

    # 4-tier Fisher sensitivity
    lines.append("## 3. 4-Tier Fisher Sensitivity & IP3 Paired Background Specificity")
    lines.append("")
    lines.append(_md_table(fisher_rows, [
        "Comparison", "Engine", "Tier", "Case_Pos", "Case_N", "Ctrl_Pos", "Ctrl_N",
        "P_OneSided_Greater", "P_TwoSided", "Case_Direct_MSMS", "Case_MBR_Only", "Case_MBR_Reliance_Pct", "Flag",
    ]))

    # Peptide inventory summary
    lines.append("## 4. Peptide Inventory & Cross-Engine Overlap")
    lines.append("")
    mq_peps = {r["Peptide_Sequence"] for r in pep_rows if "MaxQuant" in r["Engine"]}
    fp_peps = {r["Peptide_Sequence"] for r in pep_rows if "FragPipe" in r["Engine"]}
    shared = sorted(mq_peps & fp_peps)
    lines.append(
        f"- **Unique peptides:** MaxQuant = {len(mq_peps)}, FragPipe = {len(fp_peps)}, "
        f"Shared = {len(shared)}" + (f" (`{', '.join(shared)}`)" if shared else "")
    )
    lines.append("")
    lines.append(_md_table(pep_rows, [
        "Experiment", "Engine", "Peptide_Sequence", "Coords_Ref", "Length",
        "Tryptic_Status", "Missed_Cleavages", "Unique_Group",
        "Score_or_Prob", "PEP_or_Expect", "Score_Peer_Pct",
        "GALD_Det", "Ctrl_Det", "LB_Det", "Direct_MSMS_Samples", "MBR_Only_Samples",
    ]))

    # Evidence / PSM summary
    if ev_rows:
        lines.append("## 5. Streaming PSM / Evidence-Level Audit")
        lines.append("")
        lines.append(_md_table(ev_rows, [
            "Experiment", "Engine", "Source_Table", "Peptide_Sequence",
            "N_Direct_MSMS", "N_MBR_Matches", "Median_Score", "Median_Delta_Score",
            "Min_PEP_or_Expect", "Median_Abs_PPM", "RT_MSMS_Median", "RT_MBR_minus_MSMS",
            "IM_MSMS_Median", "IM_MBR_minus_MSMS",
        ]))

    # Excluded sample audit
    lines.append("## 6. Excluded Outlier Audit (`sample_14` / `sample_56`)")
    lines.append("")
    if excluded_hits:
        lines.append("_Excluded from all primary cohort stats and Fisher tests per study protocol; shown here for transparency._\n")
        lines.append(_md_table(excluded_hits, [
            "Experiment", "Engine", "Sample", "Cohort", "Evidence_Class", "Prot_Log2_LFQ", "Prot_Log2_Raw", "N_Peps_All", "Detected_Sequences",
        ]))
    else:
        lines.append("_No detections in excluded samples (`sample_14`, `sample_56`)._\n")

    md_text = "\n".join(lines)
    out_path.write_text(md_text, encoding="utf-8")
    return md_text


# =============================================================================
# 9B. CONCISE CLINICIAN-FOCUSED SUMMARY TABLES & REPORT
# =============================================================================
def _engine_display_name(engine: str) -> str:
    return {
        "MaxQuant_MBR": "MaxQuant",
        "FragPipe_MBR": "FragPipe",
        "FragPipe_noMBR": "FragPipe (no-MBR)",
    }.get(engine, engine.replace("_", " "))


def _engine_short_label(engine: str) -> str:
    return {
        "MaxQuant_MBR": "MQ",
        "FragPipe_MBR": "FP",
        "FragPipe_noMBR": "FP no-MBR",
    }.get(engine, engine)


def _format_p_short(p: float | None) -> str:
    if p is None or (isinstance(p, float) and (math.isnan(p) or math.isinf(p))):
        return "-"
    if p < 1e-3:
        return f"{p:.2e}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def _format_certainty(engine: str, score_or_prob: float | None, pep_or_expect: float | None) -> str:
    if "MaxQuant" in engine:
        if pep_or_expect is not None:
            return f"PEP = {_fmt(pep_or_expect, 4)}"
        if score_or_prob is not None:
            return f"Score = {_fmt(score_or_prob, 1)}"
        return "-"
    parts = []
    if score_or_prob is not None:
        parts.append(f"Prob = {_fmt(score_or_prob, 4)}")
    if pep_or_expect is not None:
        parts.append(f"E = {_fmt(pep_or_expect, 4)}")
    return f"{parts[0]} ({parts[1]})" if len(parts) == 2 else (parts[0] if parts else "-")


def _plain_english_verdict(verdict: dict[str, str]) -> tuple[str, str]:
    det_map = {
        "CONFIRMED PRESENT": "Confirmed present across experiments",
        "MODERATE / PARTIAL EVIDENCE": "Partial / moderate peptide evidence",
        "NOT DETECTED": "Not detected",
        "LOW-CONFIDENCE OR ARTIFACT": "Low-confidence or artifact",
    }
    det_txt = det_map.get(verdict["detection_verdict"], verdict["detection_verdict"])
    raw_enr = verdict["enrichment_verdict"]
    if raw_enr == "ROBUST GALD ENRICHMENT":
        enr_txt = "Consistently enriched in GALD (>=2 independent experiments in both engines)"
    elif raw_enr == "NOT GALD-ENRICHED":
        enr_txt = "Not reproducibly enriched in GALD (<2 independent experiments in either engine)"
    else:
        enr_txt = (
            raw_enr.replace("FRAGILE OR ENGINE-DISCORDANT", "Not consistently enriched across engines")
            .replace("MQ ", "MaxQuant ")
            .replace("FP ", "FragPipe ")
        )
    return det_txt, enr_txt


def _is_canonical_clean_pep(row: dict[str, Any]) -> bool:
    return (
        not row.get("Contaminant_Flag")
        and not row.get("Reverse_Flag")
        and row.get("In_Reference") is not False
    )


def _build_clinical_tables(
    datasets: list[dict[str, Any]],
    pg_rows: list[dict[str, Any]],
    cov_rows: list[dict[str, Any]],
    pep_rows: list[dict[str, Any]],
    fisher_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    cov_by_key = {(r["Experiment"], r["Engine"]): r for r in cov_rows}

    # Table 1: Protein detection, coverage & IP3 negative controls
    summary_rows: list[dict[str, str]] = []
    for ds in datasets:
        exp, eng = ds["experiment"], ds["engine"]
        ds_peps = [r for r in pep_rows if r["Experiment"] == exp and r["Engine"] == eng and _is_canonical_clean_pep(r)]
        n_mapped = len({r["Peptide_Sequence"] for r in ds_peps if r.get("Peptide_Sequence")})
        cov_r = cov_by_key.get((exp, eng), {})
        cov_val = cov_r.get("Coverage_Pct_All")
        cov_str = f"{cov_val:.1f}%" if cov_val is not None else "-"

        ds_pg = [r for r in pg_rows if r["Experiment"] == exp and r["Engine"] == eng]
        clean_pg = [r for r in ds_pg if not r.get("Contaminant_Flag") and not r.get("Reverse_Flag") and not r.get("SiteOnly_Flag")]
        use_pg = clean_pg or ds_pg
        if not use_pg:
            prot_cert = "Not in protein table"
        elif "MaxQuant" in eng:
            qvals = [r["Q_Value"] for r in use_pg if r.get("Q_Value") is not None]
            scores = [r["Score_or_Prob"] for r in use_pg if r.get("Score_or_Prob") is not None]
            if qvals:
                prot_cert = f"Q = {_fmt(min(qvals), 4)}"
            elif scores:
                prot_cert = f"Score = {_fmt(max(scores), 1)}"
            else:
                prot_cert = "-"
        else:
            probs = [r["Score_or_Prob"] for r in use_pg if r.get("Score_or_Prob") is not None]
            prot_cert = f"Prob = {_fmt(max(probs), 4)}" if probs else "-"

        if exp == "IP3":
            lb_sts = [st for st in ds["per_sample_state"].values() if not st["excluded"] and st["is_lb"]]
            n_lb = len(lb_sts)
            if n_lb > 0:
                n_lfq = sum(1 for st in lb_sts if st["prot_lfq_pos"])
                if ds["source_mode"] == "Raw":
                    n_msms = sum(1 for st in lb_sts if st["has_direct_msms"])
                    neg_ctrl_str = f"{n_lfq}/{n_lb} LFQ, {n_msms}/{n_lb} MS/MS"
                else:
                    neg_ctrl_str = f"{n_lfq}/{n_lb} LFQ"
            else:
                neg_ctrl_str = "-"
        else:
            neg_ctrl_str = "-"

        summary_rows.append({
            "Experiment": exp,
            "Engine": _engine_display_name(eng),
            "Mapped_Peptides": str(n_mapped),
            "Coverage_Pct": cov_str,
            "Protein_Certainty": prot_cert,
            "IP3_Neg_Controls": neg_ctrl_str,
        })

    # Table 2: Cohort presence — Pipeline LFQ vs. Raw Intensity vs. Direct MS/MS
    comp_labels = {
        "IP1": "IP1 (GALD vs. unaff. mothers)",
        "IP2": "IP2 (GALD vs. GALD spouses)",
        "IP3_mother": "IP3_mother (GALD vs. unaff. mothers)",
        "IP3_spouse": "IP3_spouse (GALD vs. GALD spouses)",
        "IP3_Paired_GALD_Liv_vs_LB": "IP3 paired GALD (liver vs. neg. ctrl)",
        "IP3_Paired_NonGALD_Liv_vs_LB": "IP3 paired non-GALD (liver vs. neg. ctrl)",
    }
    grouped_fisher: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in fisher_rows:
        if r["Tier"] == "Tier4_MultiPeptide_ge2":
            continue
        key = (r["Comparison"], r["Engine"])
        grouped_fisher.setdefault(key, {})[r["Tier"]] = r

    def _fmt_tier_cell(row: dict[str, Any] | None) -> str:
        if not row or row.get("Case_Pos") == "-":
            return "-"
        is_paired = row["Comparison"].startswith("IP3_Paired_")
        p_val = row["P_TwoSided"] if is_paired else row["P_OneSided_Greater"]
        star = " *" if (p_val is not None and p_val < 0.05) else ""
        return f"{row['Case_Pos']}/{row['Case_N']} vs. {row['Ctrl_Pos']}/{row['Ctrl_N']} (p={_format_p_short(p_val)}){star}"

    cohort_rows: list[dict[str, str]] = []
    for (comp, eng), tier_map in grouped_fisher.items():
        cohort_rows.append({
            "Comparison": comp_labels.get(comp, comp),
            "Engine": _engine_display_name(eng),
            "LFQ_Pipeline": _fmt_tier_cell(tier_map.get("Tier1_Protein_LFQ_gt0")),
            "Raw_Intensity": _fmt_tier_cell(tier_map.get("Tier2_Protein_RawInt_gt0")),
            "Direct_MSMS_Only": _fmt_tier_cell(tier_map.get("Tier3_Direct_MSMS_Only")),
        })

    # Table 3: Relevant clean canonical mapped peptides & identification certainty
    peptide_display_rows: list[dict[str, str]] = []
    excluded_peps: list[dict[str, Any]] = []
    mq_clean: set[str] = set()
    fp_clean: set[str] = set()
    for r in pep_rows:
        if not _is_canonical_clean_pep(r):
            excluded_peps.append(r)
            continue
        seq = r["Peptide_Sequence"]
        if "MaxQuant" in r["Engine"]:
            mq_clean.add(seq)
        elif "FragPipe" in r["Engine"]:
            fp_clean.add(seq)
        peptide_display_rows.append({
            "Experiment": r["Experiment"],
            "Engine": _engine_display_name(r["Engine"]),
            "Peptide": seq,
            "Region_AA": str(r.get("Coords_Ref") or "-"),
            "Certainty": _format_certainty(r["Engine"], r.get("Score_or_Prob"), r.get("PEP_or_Expect")),
            "GALD": str(r.get("GALD_Det") or "-"),
            "Control": str(r.get("Ctrl_Det") or "-"),
            "Direct_MSMS_Samples": str(r.get("Direct_MSMS_Samples", 0)),
            "MBR_Only_Samples": str(r.get("MBR_Only_Samples", 0)),
        })

    shared_peps = sorted(mq_clean & fp_clean)
    return {
        "summary_rows": summary_rows,
        "cohort_rows": cohort_rows,
        "peptide_display_rows": peptide_display_rows,
        "excluded_peps": excluded_peps,
        "shared_peps": shared_peps,
        "n_mq_clean": len(mq_clean),
        "n_fp_clean": len(fp_clean),
    }


def _ascii_table(rows: list[dict[str, str]], cols: list[tuple[str, str]]) -> str:
    if not rows:
        return "  (no entries)"
    widths = [
        max(len(label), max(len(str(r.get(key, "-"))) for r in rows))
        for key, label in cols
    ]
    header = "  " + " | ".join(label.ljust(w) for (_, label), w in zip(cols, widths))
    sep = "  " + "-+-".join("-" * w for w in widths)
    body = [
        "  " + " | ".join(str(r.get(key, "-")).ljust(w) for (key, _), w in zip(cols, widths))
        for r in rows
    ]
    return "\n".join([header, sep] + body)


def render_clinical_markdown_report(
    out_path: Path,
    target_gene: str,
    ref_acc: str,
    ref_len: int,
    tables: dict[str, Any],
    verdict: dict[str, str],
    used_fallback: bool = False,
) -> str:
    det_txt, enr_txt = _plain_english_verdict(verdict)
    ref_tag = f" (`{ref_acc}`, {ref_len} aa)" if ref_acc and ref_len else ""
    lines: list[str] = [
        f"# Clinical Peptide-Level Summary: `{target_gene}`{ref_tag}",
        "",
        f"- **Protein presence:** {det_txt}",
        f"- **GALD specificity:** {enr_txt}",
    ]
    if used_fallback:
        lines.append("- **Note:** One or more runs used cached `.pkl` tables because raw engine files were unavailable (direct MS/MS vs. MBR attribution unavailable for those runs).")
    lines.extend([
        "",
        "### How to read these numbers",
        "- **MaxQuant `PEP` (Posterior Error Probability):** probability that a peptide match is incorrect (lower = more certain; e.g., `< 0.01` is high confidence).",
        "- **FragPipe `Prob` / `E`:** PeptideProphet probability that a peptide match is correct (`0–1`, higher = more certain) and Expectation value (lower = more certain).",
        "- **Pipeline LFQ vs. Raw Intensity vs. Direct MS/MS:** LFQ shows normalized abundances retained by the main pipeline; Raw Intensity and Direct MS/MS reveal whether absences reflect genuine non-detection or MaxLFQ quantification dropouts.",
        "",
        "## Table 1. Protein Detection, Coverage & Negative Controls",
        "",
        _md_table(tables["summary_rows"], [
            "Experiment", "Engine", "Mapped_Peptides", "Coverage_Pct", "Protein_Certainty", "IP3_Neg_Controls",
        ]),
        "## Table 2. Cohort Presence (Exact Unique Samples, `sample_14` & `sample_56` Excluded)",
        "",
        "_Values show `k/n` unique samples positive in GALD vs. control (or liver lysate vs. paired negative controls). `*` marks `p < 0.05` (one-sided Fisher's exact test for GALD vs. control; two-sided exact McNemar test for paired IP3 liver vs. negative controls)._",
        "",
        _md_table(tables["cohort_rows"], [
            "Comparison", "Engine", "LFQ_Pipeline", "Raw_Intensity", "Direct_MSMS_Only",
        ]),
        "## Table 3. Mapped Peptides & Identification Certainty",
        "",
        _md_table(tables["peptide_display_rows"], [
            "Experiment", "Engine", "Peptide", "Region_AA", "Certainty",
            "GALD", "Control", "Direct_MSMS_Samples", "MBR_Only_Samples",
        ]),
    ])
    shared = tables["shared_peps"]
    shared_txt = f" (`{', '.join(shared)}`)" if shared else ""
    lines.append(
        f"**Cross-engine peptide overlap:** MaxQuant = {tables['n_mq_clean']} clean mapped peptide(s), "
        f"FragPipe = {tables['n_fp_clean']}, Shared = {len(shared)}{shared_txt}."
    )
    if tables["excluded_peps"]:
        ex_list = sorted({f"{r['Peptide_Sequence']} ({r['Experiment']} {_engine_display_name(r['Engine'])})" for r in tables["excluded_peps"]})
        lines.append(f"\n**Unmapped / flagged peptides excluded from Table 3:** {', '.join(ex_list)}.")
    lines.append("\n_Excluded outlier samples (`sample_14` and paired IP3 negative control `sample_56`) were omitted from all counts and p-values._\n")

    md_text = "\n".join(lines)
    out_path.write_text(md_text, encoding="utf-8")
    return md_text


def print_clinical_stdout(
    target_gene: str,
    ref_acc: str,
    ref_len: int,
    tables: dict[str, Any],
    verdict: dict[str, str],
    summary_path: Path,
    fig_base: Path | None,
    full_tsv_written: bool,
    matrix_md_path: Path | None = None,
    matrix_tsv_path: Path | None = None,
    matrix_pdf_path: Path | None = None,
    matrix_png_paths: list[Path] | None = None,
) -> None:
    det_txt, enr_txt = _plain_english_verdict(verdict)
    ref_tag = f" ({ref_acc}, {ref_len} aa)" if ref_acc and ref_len else ""
    print("\n" + "=" * 92)
    print(f"{target_gene} — Clinical Peptide & Protein Summary{ref_tag}")
    print("=" * 92)
    print(f"  Protein presence : {det_txt}")
    print(f"  GALD specificity : {enr_txt}")

    print("\n1. Protein Detection, Coverage & IP3 Negative Controls")
    print(_ascii_table(tables["summary_rows"], [
        ("Experiment", "Run"),
        ("Engine", "Engine"),
        ("Mapped_Peptides", "Peptides"),
        ("Coverage_Pct", "Coverage"),
        ("Protein_Certainty", "Protein certainty"),
        ("IP3_Neg_Controls", "IP3 neg. controls"),
    ]))

    print("\n2. Cohort Presence — Unique Analyzed Samples (sample_14 / sample_56 excluded; * p < 0.05)")
    print(_ascii_table(tables["cohort_rows"], [
        ("Comparison", "Comparison"),
        ("Engine", "Engine"),
        ("LFQ_Pipeline", "Pipeline LFQ"),
        ("Raw_Intensity", "Raw intensity"),
        ("Direct_MSMS_Only", "Direct MS/MS only"),
    ]))

    print("\n3. Mapped Peptides & Identification Certainty (unique samples)")
    print(_ascii_table(tables["peptide_display_rows"], [
        ("Experiment", "Run"),
        ("Engine", "Engine"),
        ("Peptide", "Peptide"),
        ("Region_AA", "aa"),
        ("Certainty", "Certainty (PEP / Prob & E)"),
        ("GALD", "GALD"),
        ("Control", "Control"),
        ("Direct_MSMS_Samples", "MS/MS"),
        ("MBR_Only_Samples", "MBR-only"),
    ]))

    shared = tables["shared_peps"]
    shared_txt = f" ({', '.join(shared)})" if shared else ""
    print(
        f"\n  Shared peptides  : {len(shared)} across MaxQuant ({tables['n_mq_clean']}) "
        f"& FragPipe ({tables['n_fp_clean']}){shared_txt}"
    )
    if tables["excluded_peps"]:
        ex_seqs = sorted({r["Peptide_Sequence"] for r in tables["excluded_peps"]})
        print(f"  Excluded/unmapped: {', '.join(ex_seqs)}")
    print("  Note             : MaxQuant PEP = error chance (lower is better); FragPipe Prob = confidence (0-1, higher is better).")
    print("-" * 92)
    print(f"  Summary saved    : {summary_path}")
    if fig_base is not None:
        print(f"  Figure saved     : {fig_base}.pdf / .png")
    if matrix_md_path is not None:
        print(f"  Matrix table     : {matrix_md_path}")
    if matrix_tsv_path is not None:
        print(f"  Matrix scores    : {matrix_tsv_path}")
    if matrix_pdf_path is not None:
        n_png = len(matrix_png_paths or [])
        png_note = f" (+ {n_png} PNGs)" if n_png else ""
        print(f"  Matrix figure    : {matrix_pdf_path}{png_note}")
    if full_tsv_written:
        print(f"  Full TSV archive : {summary_path.parent}")


def render_diagnostic_figure(
    out_base: Path,
    target_gene: str,
    ref_acc: str,
    ref_seq: str,
    tryptic_peps: list[dict[str, Any]],
    datasets: list[dict[str, Any]],
    cov_rows: list[dict[str, Any]],
    pep_rows: list[dict[str, Any]],
) -> bool:
    """Create compact 2-panel clinician-ready peptide & sample-detection figure (PDF + 300 DPI PNG)."""
    if not HAS_MATPLOTLIB or not datasets:
        return False

    fig = plt.figure(figsize=(13.0, 5.2), dpi=150)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.25], wspace=0.30)
    fig.suptitle(
        f"{target_gene} Peptide & Sample Detection Summary"
        + (f" ({ref_acc}, {len(ref_seq)} aa)" if ref_acc and ref_seq else ""),
        fontsize=13, fontweight="bold", y=0.97,
    )

    cov_by_key = {(r["Experiment"], r["Engine"]): r for r in cov_rows}

    # Panel A: Mapped clean canonical peptides along the protein sequence
    ax_a = fig.add_subplot(gs[0, 0])
    if ref_seq:
        ref_len = len(ref_seq)
        y_labels: list[str] = []
        used_unknown = False
        for y_pos, ds in enumerate(datasets):
            eng_lbl = _engine_display_name(ds["engine"])
            y_labels.append(f"{ds['experiment']} {eng_lbl}")
            ax_a.barh(y_pos, ref_len, height=0.52, color="#e5e7eb", edgecolor="#9ca3af", lw=0.6)
            ds_peps = [
                p for p in pep_rows
                if p["Experiment"] == ds["experiment"]
                and p["Engine"] == ds["engine"]
                and _is_canonical_clean_pep(p)
            ]
            seen_seqs: set[str] = set()
            for p in ds_peps:
                coords = str(p.get("Coords_Ref", ""))
                if "-" not in coords:
                    continue
                st_str, en_str = coords.split("-", 1)
                st_i, en_i = int(st_str), int(en_str)
                seen_seqs.add(p["Peptide_Sequence"])
                if p["Direct_MSMS_Samples"] > 0:
                    color = "#1d4ed8"
                elif p["MBR_Only_Samples"] > 0:
                    color = "#d97706"
                else:
                    color = "#6b7280"
                    used_unknown = True
                ax_a.barh(
                    y_pos, en_i - st_i + 1, left=st_i - 1, height=0.52,
                    color=color, alpha=0.92, edgecolor="white", lw=0.5,
                )
            cov_val = cov_by_key.get((ds["experiment"], ds["engine"]), {}).get("Coverage_Pct_All")
            cov_str = f"{cov_val:.1f}%" if cov_val is not None else "-"
            ax_a.text(
                ref_len + max(3.0, 0.025 * ref_len), y_pos,
                f"{len(seen_seqs)} peps ({cov_str})",
                va="center", ha="left", fontsize=7.5, color="#1f2937",
            )
        ax_a.set_yticks(range(len(y_labels)))
        ax_a.set_yticklabels(y_labels, fontsize=8)
        ax_a.set_xlim(0, ref_len * 1.34)
        ax_a.set_xlabel("Amino acid position", fontsize=9)
        ax_a.invert_yaxis()
        handles_a = [
            Patch(facecolor="#1d4ed8", label="Direct MS/MS"),
            Patch(facecolor="#d97706", label="MBR only"),
        ]
        if used_unknown:
            handles_a.append(Patch(facecolor="#6b7280", label="ID type unavailable"))
        ax_a.legend(handles=handles_a, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=len(handles_a), fontsize=7.5, frameon=False)
    else:
        ax_a.text(0.5, 0.5, "No reference sequence supplied", ha="center", va="center", fontsize=9)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title(f"A. Mapped Peptides Along {target_gene}", fontsize=10, fontweight="bold", loc="left", pad=8)

    # Panel B: Sample detection rate across cohorts (Direct MS/MS vs. LFQ dropout vs. MBR)
    ax_b = fig.add_subplot(gs[0, 1])
    cohort_order = [COHORT_GALD, COHORT_NORMAL, COHORT_SPOUSE, COHORT_GALD_LB, COHORT_NORMAL_LB, COHORT_SPOUSE_LB]
    cohort_short_map = {
        COHORT_GALD: "GALD",
        COHORT_NORMAL: "Unaff. mothers",
        COHORT_SPOUSE: "Spouses",
        COHORT_GALD_LB: "GALD (neg. ctrl)",
        COHORT_NORMAL_LB: "Unaff. (neg. ctrl)",
        COHORT_SPOUSE_LB: "Spouses (neg. ctrl)",
    }
    bar_labels: list[str] = []
    c_msms_lfq, c_msms_nol, c_mbr_lfq, c_mbr_nol, c_other = [], [], [], [], []
    for ds in datasets:
        eng_s = _engine_short_label(ds["engine"])
        for coh in cohort_order:
            sts = [st for st in ds["per_sample_state"].values() if not st["excluded"] and st["cohort"] == coh]
            n_tot = len(sts)
            if n_tot == 0:
                continue
            bar_labels.append(f"{ds['experiment']} {eng_s}\n{cohort_short_map.get(coh, coh)}")
            c_msms_lfq.append(100.0 * sum(1 for st in sts if st["evidence_class"] == "Direct MS/MS + LFQ") / n_tot)
            c_msms_nol.append(100.0 * sum(1 for st in sts if st["evidence_class"] == "Direct MS/MS (LFQ=0)") / n_tot)
            c_mbr_lfq.append(100.0 * sum(1 for st in sts if st["evidence_class"] == "MBR only + LFQ") / n_tot)
            c_mbr_nol.append(100.0 * sum(1 for st in sts if st["evidence_class"] == "MBR only (LFQ=0)") / n_tot)
            c_other.append(100.0 * sum(1 for st in sts if st["evidence_class"] in ("LFQ positive (ID type unavailable)", "Raw positive (LFQ=0)")) / n_tot)
    x = list(range(len(bar_labels)))
    bottoms = [0.0] * len(x)
    series = [
        (c_msms_lfq, "#1e40af", "Direct MS/MS (LFQ > 0)"),
        (c_msms_nol, "#60a5fa", "Direct MS/MS (LFQ = 0, dropped by MaxLFQ)"),
        (c_mbr_lfq, "#f59e0b", "MBR only (LFQ > 0)"),
        (c_mbr_nol, "#fde68a", "MBR only (LFQ = 0)"),
    ]
    if any(v > 0 for v in c_other):
        series.append((c_other, "#9ca3af", "LFQ/Raw pos (ID type unavail.)"))
    for vals, color, lab in series:
        ax_b.bar(x, vals, bottom=bottoms, color=color, width=0.72, label=lab)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(bar_labels, fontsize=6.5, rotation=52, ha="right")
    ax_b.set_ylim(0, 105)
    ax_b.set_ylabel("% of analyzed samples", fontsize=9)
    ax_b.yaxis.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
    ax_b.set_axisbelow(True)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2, fontsize=7.0, frameon=False)
    ax_b.set_title("B. Sample Detection Rate (Direct MS/MS vs. MBR)", fontsize=10, fontweight="bold", loc="left", pad=8)

    fig.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.29)
    fig.savefig(f"{out_base}.pdf", format="pdf")
    fig.savefig(f"{out_base}.png", dpi=300)
    plt.close(fig)
    return True


def _format_cell_score(metric: str, val: float | None) -> str:
    """Format a per-sample direct MS/MS PEP or FragPipe probability compactly for matrix cells."""
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "MS/MS"
    if metric == "PEP":
        if val == 0.0:
            return "0"
        if val < 1e-3:
            return re.sub(r"e([+-])0+(\d)", r"e\1\2", f"{val:.0e}")
        if val < 0.1:
            return f"{val:.3f}"
        return f"{val:.2f}"
    if metric == "Prob":
        if val >= 0.9995:
            return "1.00"
        return f"{val:.3f}"
    return f"{val:.3g}"


def _parse_region_sort_key(coords: str, seq: str) -> tuple[int, int, str]:
    c = str(coords or "").strip()
    if "-" in c:
        parts = c.split("-", 1)
        if parts[0].isdigit() and parts[1].isdigit():
            return (int(parts[0]), int(parts[1]), seq)
    return (999999, 999999, seq)


def _format_region_label(coords: str) -> str:
    c = str(coords or "").strip()
    if "-" in c:
        parts = c.split("-", 1)
        if parts[0].isdigit() and parts[1].isdigit():
            return f"aa {int(parts[0])}–{int(parts[1])}"
    return c if c else "-"


def _build_per_sample_peptide_matrix_data(
    datasets: list[dict[str, Any]],
    target_gene: str,
) -> list[dict[str, Any]]:
    """Build aligned per-sample × peptide evidence matrices grouped by experiment."""
    exp_rank = {"IP1": 0, "IP2": 1, "IP3": 2}
    eng_rank = {"MaxQuant_MBR": 0, "FragPipe_MBR": 1, "FragPipe_noMBR": 2}
    liver_cohort_order = [COHORT_GALD, COHORT_NORMAL, COHORT_SPOUSE]
    lb_cohort_order = [COHORT_GALD_LB, COHORT_NORMAL_LB, COHORT_SPOUSE_LB]
    cohort_short = {
        COHORT_GALD: "GALD",
        COHORT_NORMAL: "Unaff.",
        COHORT_SPOUSE: "Spouses",
        COHORT_GALD_LB: "GALD neg.",
        COHORT_NORMAL_LB: "Unaff. neg.",
        COHORT_SPOUSE_LB: "Spouses neg.",
    }
    cohort_full = {
        COHORT_GALD: "GALD mothers",
        COHORT_NORMAL: "Unaffected mothers",
        COHORT_SPOUSE: "GALD spouses",
        COHORT_GALD_LB: "GALD negative controls",
        COHORT_NORMAL_LB: "Unaffected negative controls",
        COHORT_SPOUSE_LB: "Spouse negative controls",
    }

    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ds in datasets:
        by_exp[ds["experiment"]].append(ds)

    pages: list[dict[str, Any]] = []
    sorted_exps = sorted(by_exp.keys(), key=lambda e: (exp_rank.get(e, 99), e))
    for exp in sorted_exps:
        exp_ds = sorted(by_exp[exp], key=lambda d: (eng_rank.get(d["engine"], 99), d["engine"]))

        # Union of non-excluded samples across all engines in this experiment
        sample_meta: dict[str, dict[str, Any]] = {}
        for ds in exp_ds:
            for s, st in ds["per_sample_state"].items():
                if st.get("excluded"):
                    continue
                if s not in sample_meta:
                    sample_meta[s] = {
                        "sample": s,
                        "sample_num": st.get("sample_num") if st.get("sample_num") is not None else extract_sample_num(s),
                        "cohort": st["cohort"],
                        "is_lb": bool(st.get("is_lb")),
                    }

        def _sort_cohort(cohs: list[str]) -> list[str]:
            out_s: list[str] = []
            for coh in cohs:
                members = [m for m in sample_meta.values() if m["cohort"] == coh]
                members.sort(key=lambda m: (m["sample_num"] if m["sample_num"] is not None else 9999, m["sample"]))
                out_s.extend(m["sample"] for m in members)
            return out_s

        liver_samples = _sort_cohort(liver_cohort_order)
        lb_samples = _sort_cohort(lb_cohort_order)

        # Include negative-control columns only when at least one engine has a signal there
        any_lb_hit = False
        if lb_samples:
            for ds in exp_ds:
                state = ds["per_sample_state"]
                for s in lb_samples:
                    st = state.get(s)
                    if st and (st.get("prot_lfq_pos") or st.get("prot_raw_pos")):
                        any_lb_hit = True
                        break
                if any_lb_hit:
                    break
                for pr in ds["pep_records"]:
                    if not _is_canonical_clean_pep(pr):
                        continue
                    if any(pr["sample_hits"].get(s) is not None for s in lb_samples):
                        any_lb_hit = True
                        break
                if any_lb_hit:
                    break

        if lb_samples and not any_lb_hit:
            samples = liver_samples
            neg_ctrl_note = f"{exp} matched negative controls: 0/{len(lb_samples)} detected across all engines"
        elif lb_samples:
            samples = liver_samples + lb_samples
            neg_ctrl_note = ""
        else:
            samples = liver_samples
            neg_ctrl_note = ""

        # Build contiguous cohort group spans aligned with sample columns
        cohort_groups: list[dict[str, Any]] = []
        active_order = liver_cohort_order + (lb_cohort_order if (lb_samples and any_lb_hit) else [])
        idx_pos = 0
        for coh in active_order:
            idxs = [i for i, s in enumerate(samples) if sample_meta[s]["cohort"] == coh]
            if idxs:
                cohort_groups.append({
                    "cohort": coh,
                    "short": cohort_short.get(coh, coh),
                    "full": cohort_full.get(coh, coh),
                    "start": idx_pos,
                    "end": idx_pos + len(idxs),
                    "indices": idxs,
                    "n": len(idxs),
                })
                idx_pos += len(idxs)

        sample_labels = [
            f"S{sample_meta[s]['sample_num']}" if sample_meta[s]["sample_num"] is not None else s
            for s in samples
        ]

        blocks: list[dict[str, Any]] = []
        page_excluded_peps: set[str] = set()
        for ds in exp_ds:
            eng = ds["engine"]
            metric = "PEP" if "MaxQuant" in eng else "Prob"
            state = ds["per_sample_state"]
            pg_list = ds["pg_rows"]
            clean_pg = [
                r for r in pg_list
                if not r.get("Contaminant_Flag") and not r.get("Reverse_Flag") and not r.get("SiteOnly_Flag")
            ]
            use_pg = clean_pg or pg_list
            not_in_prot_table = len(pg_list) == 0
            if not use_pg:
                prot_cert = "Not in protein table"
            elif "MaxQuant" in eng:
                qvals = [r["Q_Value"] for r in use_pg if r.get("Q_Value") is not None]
                scores = [r["Score_or_Prob"] for r in use_pg if r.get("Score_or_Prob") is not None]
                if qvals:
                    prot_cert = f"Q = {_fmt(min(qvals), 4)}"
                elif scores:
                    prot_cert = f"Score = {_fmt(max(scores), 1)}"
                else:
                    prot_cert = "-"
            else:
                probs = [r["Score_or_Prob"] for r in use_pg if r.get("Score_or_Prob") is not None]
                prot_cert = f"Prob = {_fmt(max(probs), 4)}" if probs else "-"

            protein_cells: list[dict[str, Any]] = []
            for s in samples:
                st = state.get(s)
                if st and st.get("prot_lfq_pos"):
                    protein_cells.append({
                        "status": "detected",
                        "text": "Yes",
                        "tsv_text": "Yes",
                        "log2_lfq": st.get("prot_log2_lfq"),
                        "log2_raw": st.get("prot_log2_raw"),
                    })
                elif st and st.get("prot_raw_pos"):
                    protein_cells.append({
                        "status": "dropped_lfq",
                        "text": "No*",
                        "tsv_text": "No (Raw>0, LFQ=0)",
                        "log2_lfq": st.get("prot_log2_lfq"),
                        "log2_raw": st.get("prot_log2_raw"),
                    })
                else:
                    protein_cells.append({
                        "status": "absent",
                        "text": "No",
                        "tsv_text": "No",
                        "log2_lfq": st.get("prot_log2_lfq") if st else None,
                        "log2_raw": st.get("prot_log2_raw") if st else None,
                    })
            prot_tally = [
                (sum(1 for i in grp["indices"] if protein_cells[i]["status"] == "detected"), grp["n"])
                for grp in cohort_groups
            ]

            # Deduplicate clean canonical peptides by sequence, keeping richest record
            dedup_peps: dict[str, dict[str, Any]] = {}
            block_excluded: set[str] = set()
            for pr in ds["pep_records"]:
                seq = pr.get("Peptide_Sequence", "")
                if not _is_canonical_clean_pep(pr):
                    if seq:
                        block_excluded.add(seq)
                        page_excluded_peps.add(seq)
                    continue
                if not seq:
                    continue
                prev = dedup_peps.get(seq)
                cand_rank = (len(pr["sample_hits"]), int(pr.get("Score_or_Prob") is not None or pr.get("PEP_or_Expect") is not None))
                prev_rank = (
                    (len(prev["sample_hits"]), int(prev.get("Score_or_Prob") is not None or prev.get("PEP_or_Expect") is not None))
                    if prev is not None else (-1, -1)
                )
                if cand_rank > prev_rank:
                    dedup_peps[seq] = pr

            ordered_peps = sorted(
                dedup_peps.values(),
                key=lambda pr: _parse_region_sort_key(pr.get("Coords_Ref", ""), pr["Peptide_Sequence"]),
            )
            pep_matrix_rows: list[dict[str, Any]] = []
            missing_msms_score_cells: list[tuple[str, str]] = []
            for pr in ordered_peps:
                seq = pr["Peptide_Sequence"]
                coords_raw = str(pr.get("Coords_Ref") or "-")
                region_label = _format_region_label(coords_raw)
                run_best = pr.get("PEP_or_Expect") if metric == "PEP" else pr.get("Score_or_Prob")
                hits = pr["sample_hits"]
                cells: list[dict[str, Any]] = []
                for s in samples:
                    hit = hits.get(s)
                    if hit is None:
                        cells.append({
                            "mode": "absent",
                            "metric": metric,
                            "score": None,
                            "expect": None,
                            "mbr_evidence_pep": None,
                            "run_best": run_best,
                            "text": "",
                        })
                    elif hit.get("msms"):
                        sc = hit.get("pep_msms") if metric == "PEP" else hit.get("prob_msms")
                        ex = None if metric == "PEP" else hit.get("expect_msms")
                        if sc is None or (isinstance(sc, float) and (math.isnan(sc) or math.isinf(sc))):
                            missing_msms_score_cells.append((seq, s))
                        cells.append({
                            "mode": "msms",
                            "metric": metric,
                            "score": sc,
                            "expect": ex,
                            "mbr_evidence_pep": None,
                            "run_best": run_best,
                            "text": _format_cell_score(metric, sc),
                        })
                    elif hit.get("mbr"):
                        cells.append({
                            "mode": "mbr",
                            "metric": metric,
                            "score": None,
                            "expect": None,
                            "mbr_evidence_pep": hit.get("pep_mbr"),
                            "run_best": run_best,
                            "text": "MBR",
                        })
                    else:
                        cells.append({
                            "mode": "int_only",
                            "metric": metric,
                            "score": None,
                            "expect": None,
                            "mbr_evidence_pep": None,
                            "run_best": run_best,
                            "text": "Int+",
                        })
                tally = [
                    (sum(1 for i in grp["indices"] if cells[i]["mode"] != "absent"), grp["n"])
                    for grp in cohort_groups
                ]
                pep_matrix_rows.append({
                    "sequence": seq,
                    "coords_raw": coords_raw,
                    "region_label": region_label,
                    "label": f"{seq} ({region_label})" if region_label != "-" else seq,
                    "run_best": run_best,
                    "cells": cells,
                    "tally": tally,
                })

            prot_row_label = (
                f"{target_gene} protein (not in protein table)"
                if not_in_prot_table
                else f"{target_gene} protein (LFQ)"
            )
            blocks.append({
                "experiment": exp,
                "engine": eng,
                "engine_label": _engine_display_name(eng),
                "metric": metric,
                "not_in_prot_table": not_in_prot_table,
                "protein_certainty": prot_cert,
                "protein_row_label": prot_row_label,
                "protein_cells": protein_cells,
                "protein_tally": prot_tally,
                "peptides": pep_matrix_rows,
                "excluded_peps": sorted(block_excluded),
                "missing_msms_score_cells": missing_msms_score_cells,
                "score_source_note": ds.get("score_source_note", ""),
            })

        pages.append({
            "experiment": exp,
            "samples": samples,
            "sample_labels": sample_labels,
            "sample_cohorts": [sample_meta[s]["cohort"] for s in samples],
            "cohort_groups": cohort_groups,
            "blocks": blocks,
            "neg_ctrl_note": neg_ctrl_note,
            "excluded_peps": sorted(page_excluded_peps),
        })

    return pages


def _warn_missing_msms_scores(matrix_pages: list[dict[str, Any]]) -> None:
    """Emit explicit diagnostic warnings whenever direct MS/MS cells lack per-sample scores."""
    for page in matrix_pages:
        exp = page["experiment"]
        for block in page["blocks"]:
            missing = block.get("missing_msms_score_cells") or []
            if not missing:
                continue
            def _short_s(s_id: str) -> str:
                n = extract_sample_num(s_id)
                return f"S{n}" if n is not None else s_id
            examples = ", ".join(f"{seq}@{_short_s(s)}" for seq, s in missing[:6])
            if len(missing) > 6:
                examples += f", ... (+{len(missing) - 6} more)"
            reason = (
                block.get("score_source_note")
                or "marked MS/MS in summary table, but no matching sample score found in evidence.txt/msms.txt or psm.tsv"
            )
            print(
                f"[WARN] {exp} {block['engine_label']}: {len(missing)} direct MS/MS cell(s) lacked a "
                f"per-sample {block['metric']} score and are shown as 'MS/MS' ({reason}; cells: {examples})."
            )


def write_per_sample_peptide_tables(
    out_dir: Path,
    target_gene: str,
    ref_acc: str,
    ref_len: int,
    matrix_pages: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Write tidy per-sample peptide score TSV and wide Markdown mirror of the matrix figure."""
    tsv_path = out_dir / f"{target_gene}_Per_Sample_Peptide_Scores.tsv"
    md_path = out_dir / f"{target_gene}_Per_Sample_Peptide_Matrix.md"

    fieldnames = [
        "Experiment", "Engine", "Sample", "Cohort",
        "Protein_LFQ_Detected", "Protein_Log2_LFQ", "Protein_Log2_Raw",
        "Peptide_Sequence", "Region_AA", "Detection_Mode", "Score_Metric",
        "Sample_MSMS_Score", "Sample_MSMS_Expect", "Run_Best_Score", "MBR_Evidence_PEP",
    ]
    mode_label = {
        "msms": "Direct MS/MS",
        "mbr": "MBR",
        "int_only": "Intensity only",
        "absent": "Not detected",
    }

    tsv_rows: list[dict[str, Any]] = []
    for page in matrix_pages:
        exp = page["experiment"]
        samples = page["samples"]
        cohorts = page["sample_cohorts"]
        for block in page["blocks"]:
            eng_lbl = block["engine_label"]
            metric = block["metric"]
            p_cells = block["protein_cells"]
            peps = block["peptides"]
            for idx, s in enumerate(samples):
                p_cell = p_cells[idx]
                coh = cohorts[idx]
                base = {
                    "Experiment": exp,
                    "Engine": eng_lbl,
                    "Sample": s,
                    "Cohort": coh,
                    "Protein_LFQ_Detected": p_cell["tsv_text"],
                    "Protein_Log2_LFQ": "" if p_cell["log2_lfq"] is None else p_cell["log2_lfq"],
                    "Protein_Log2_Raw": "" if p_cell["log2_raw"] is None else p_cell["log2_raw"],
                    "Score_Metric": metric,
                }
                emitted = False
                for prow in peps:
                    cell = prow["cells"][idx]
                    if cell["mode"] == "absent":
                        continue
                    emitted = True
                    tsv_rows.append({
                        **base,
                        "Peptide_Sequence": prow["sequence"],
                        "Region_AA": prow["coords_raw"],
                        "Detection_Mode": mode_label.get(cell["mode"], cell["mode"]),
                        "Sample_MSMS_Score": "" if cell["score"] is None else cell["score"],
                        "Sample_MSMS_Expect": "" if cell["expect"] is None else cell["expect"],
                        "Run_Best_Score": "" if cell["run_best"] is None else cell["run_best"],
                        "MBR_Evidence_PEP": "" if cell["mbr_evidence_pep"] is None else cell["mbr_evidence_pep"],
                    })
                if not emitted and p_cell["status"] != "absent":
                    tsv_rows.append({
                        **base,
                        "Peptide_Sequence": "-",
                        "Region_AA": "-",
                        "Detection_Mode": "Not detected",
                        "Sample_MSMS_Score": "",
                        "Sample_MSMS_Expect": "",
                        "Run_Best_Score": "",
                        "MBR_Evidence_PEP": "",
                    })

    with open(tsv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for r in tsv_rows:
            writer.writerow(r)

    # Wide Markdown mirror
    ref_tag = f" ({ref_acc}, {ref_len} aa)" if ref_acc and ref_len else ""
    lines = [
        f"# {target_gene} — Per-Sample Peptide Detection & Certainty Matrix{ref_tag}",
        "",
        "- **Protein row:** `Yes` = protein LFQ > 0; `No*` = raw signal > 0 but dropped to LFQ = 0; `No` = not detected at protein level.",
        "- **Peptide cells:** MaxQuant shows per-sample direct MS/MS `PEP` (error probability, lower is better); FragPipe shows per-sample direct MS/MS `Prob` (0–1 confidence, higher is better); `MBR` = Match-Between-Runs transfer without direct MS/MS; `Int+` = intensity only; `·` = not detected.",
        "- **Exclusions:** `sample_14` and paired IP3 negative control `sample_56` are excluded from all tables.",
        "",
    ]
    coh_header_short = {
        COHORT_GALD: "GALD",
        COHORT_NORMAL: "Unaff.",
        COHORT_SPOUSE: "Spouse",
        COHORT_GALD_LB: "GALD neg.",
        COHORT_NORMAL_LB: "Unaff. neg.",
        COHORT_SPOUSE_LB: "Spouse neg.",
    }
    for page in matrix_pages:
        exp = page["experiment"]
        lines.append(f"## {exp}")
        lines.append("")
        if page["neg_ctrl_note"]:
            lines.append(f"*{page['neg_ctrl_note']}.*")
            lines.append("")
        col_headers = ["Feature"] + [
            f"{coh_header_short.get(coh, coh)} {sl}"
            for coh, sl in zip(page["sample_cohorts"], page["sample_labels"])
        ] + [f"{grp['short']} hits" for grp in page["cohort_groups"]]
        sep = ["---"] * len(col_headers)

        for block in page["blocks"]:
            score_note = "PEP, lower = better" if block["metric"] == "PEP" else "Prob, higher = better"
            lines.append(f"### {exp} — {block['engine_label']} (Protein: {block['protein_certainty']}; {score_note})")
            lines.append("")
            lines.append("| " + " | ".join(col_headers) + " |")
            lines.append("| " + " | ".join(sep) + " |")
            prot_vals = [c["text"] for c in block["protein_cells"]]
            prot_tallies = [f"{h}/{n}" for h, n in block["protein_tally"]]
            lines.append(f"| **{block['protein_row_label']}** | " + " | ".join(prot_vals + prot_tallies) + " |")
            if block["peptides"]:
                for prow in block["peptides"]:
                    row_vals = [c["text"] if c["text"] else "·" for c in prow["cells"]]
                    row_tallies = [f"{h}/{n}" for h, n in prow["tally"]]
                    r_lbl = f"`{prow['sequence']}` ({prow['region_label']})" if prow["region_label"] != "-" else f"`{prow['sequence']}`"
                    lines.append(f"| {r_lbl} | " + " | ".join(row_vals + row_tallies) + " |")
            else:
                empty_vals = ["·"] * len(page["samples"])
                empty_tallies = [f"0/{grp['n']}" for grp in page["cohort_groups"]]
                lines.append("| *(no clean canonical peptides mapped)* | " + " | ".join(empty_vals + empty_tallies) + " |")
            lines.append("")
            if block["excluded_peps"]:
                lines.append(f"*Excluded/unmapped peptide(s): {', '.join(block['excluded_peps'])}.*")
                lines.append("")
            missing_cells = block.get("missing_msms_score_cells") or []
            if missing_cells:
                reason = (
                    block.get("score_source_note")
                    or "marked MS/MS in summary table, but no matching sample score found in evidence.txt/msms.txt or psm.tsv"
                )
                lines.append(
                    f"*Warning: {len(missing_cells)} direct MS/MS cell(s) shown as 'MS/MS' because "
                    f"per-sample {block['metric']} was unavailable ({reason}).*"
                )
                lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return tsv_path, md_path


def render_per_sample_peptide_matrix_figure(
    out_dir: Path,
    target_gene: str,
    ref_acc: str,
    ref_len: int,
    matrix_pages: list[dict[str, Any]],
) -> tuple[Path | None, list[Path]]:
    """Render landscape multi-page PDF + per-experiment 300-DPI PNG per-sample peptide matrices."""
    if not HAS_MATPLOTLIB or PdfPages is None or Rectangle is None or not matrix_pages:
        return None, []

    cohort_banner_colors = {
        COHORT_GALD: "#C0392B",
        COHORT_NORMAL: "#2E86AB",
        COHORT_SPOUSE: "#2E8B57",
        COHORT_GALD_LB: "#E67E22",
        COHORT_NORMAL_LB: "#7F8C8D",
        COHORT_SPOUSE_LB: "#7F8C8D",
    }

    pdf_path = out_dir / f"{target_gene}_Per_Sample_Peptide_Matrix.pdf"
    png_paths: list[Path] = []
    ref_tag = f" ({ref_acc}, {ref_len} aa)" if ref_acc and ref_len else ""

    with PdfPages(str(pdf_path)) as pdf:
        for page in matrix_pages:
            samples = page["samples"]
            blocks = page["blocks"]
            if not samples or not blocks:
                continue

            exp = page["experiment"]
            n_samples = len(samples)
            cohort_groups = page["cohort_groups"]
            cell_w = 0.40 if n_samples <= 30 else 0.36
            left_in = 3.65
            right_in = 1.95 if len(cohort_groups) <= 3 else 3.10
            row_h = 0.34
            prot_h_u = 1.24  # ~0.42 in protein status row
            engine_gap_in = 0.58
            top_in = 1.32
            bottom_in = 1.25

            block_units = [max(1, len(b["peptides"])) + 1.35 for b in blocks]
            body_h = sum(u * row_h for u in block_units) + max(0, len(blocks) - 1) * engine_gap_in
            fig_w = left_in + n_samples * cell_w + right_in
            fig_h = top_in + body_h + bottom_in

            fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
            fig.suptitle(
                f"{exp}: {target_gene}{ref_tag} — Per-Sample Peptide Scores & Protein Detection",
                fontsize=12.5, fontweight="bold", y=1.0 - (0.28 / fig_h), color="#111827",
            )

            mean_block_h = max(0.1, sum(u * row_h for u in block_units) / len(blocks))
            gs = gridspec.GridSpec(
                len(blocks), 1,
                height_ratios=block_units,
                hspace=engine_gap_in / mean_block_h,
            )
            fig.subplots_adjust(
                left=left_in / fig_w,
                right=1.0 - (right_in / fig_w),
                top=1.0 - (top_in / fig_h),
                bottom=bottom_in / fig_h,
            )

            for b_idx, block in enumerate(blocks):
                ax = fig.add_subplot(gs[b_idx, 0])
                peps = block["peptides"]
                n_peps_draw = max(1, len(peps))
                y_total = prot_h_u + n_peps_draw
                metric = block["metric"]

                ax.set_xlim(0, n_samples)
                ax.set_ylim(y_total, 0)
                ax.set_xticks([])
                for spine_name in ("top", "right", "bottom", "left"):
                    ax.spines[spine_name].set_visible(False)

                # Engine block title above each grid
                score_desc = (
                    "per-sample MS/MS PEP (lower = better)"
                    if metric == "PEP"
                    else "per-sample MS/MS Prob (0–1, higher = better)"
                )
                title_y = -1.16 if b_idx == 0 else -0.20
                ax.text(
                    0.0, title_y,
                    f"{block['engine_label']} — {score_desc}  |  Protein: {block['protein_certainty']}",
                    ha="left", va="bottom", fontsize=8.8, fontweight="bold",
                    color="#111827", clip_on=False,
                )

                # Cohort banner & top sample labels on top engine block
                if b_idx == 0:
                    for grp in cohort_groups:
                        c_color = cohort_banner_colors.get(grp["cohort"], "#6b7280")
                        span_w = grp["end"] - grp["start"]
                        ax.add_patch(Rectangle(
                            (grp["start"], -0.96), span_w, 0.54,
                            facecolor=c_color, edgecolor="white", linewidth=1.0,
                            clip_on=False, zorder=3,
                        ))
                        b_label = f"{grp['full']} (n={grp['n']})" if span_w >= 8 else f"{grp['short']} (n={grp['n']})"
                        ax.text(
                            grp["start"] + span_w / 2.0, -0.69, b_label,
                            ha="center", va="center", fontsize=7.0, fontweight="bold",
                            color="white", clip_on=False, zorder=4,
                        )
                    for s_idx, s_lbl in enumerate(page["sample_labels"]):
                        ax.text(
                            s_idx + 0.5, -0.18, s_lbl,
                            ha="center", va="center", fontsize=6.0, fontweight="bold",
                            color="#374151", clip_on=False,
                        )
                    tally_hdr = " | ".join(grp["short"] for grp in cohort_groups)
                    ax.text(
                        n_samples + 0.25, -0.18, tally_hdr,
                        ha="left", va="center", fontsize=6.4, fontweight="bold",
                        color="#374151", clip_on=False,
                    )

                # Bottom sample labels on lowest engine block
                if b_idx == len(blocks) - 1:
                    for s_idx, s_lbl in enumerate(page["sample_labels"]):
                        ax.text(
                            s_idx + 0.5, y_total + 0.24, s_lbl,
                            ha="center", va="center", fontsize=6.0, fontweight="bold",
                            color="#374151", clip_on=False,
                        )

                # Protein detection status row (top row, taller)
                for s_idx, p_cell in enumerate(block["protein_cells"]):
                    status = p_cell["status"]
                    if status == "detected":
                        fc, tc, fw = "#15803d", "#ffffff", "bold"
                    elif status == "dropped_lfq":
                        fc, tc, fw = "#fecaca", "#991b1b", "bold"
                    else:
                        fc, tc, fw = "#f3f4f6", "#6b7280", "normal"
                    ax.add_patch(Rectangle(
                        (s_idx, 0.0), 1.0, prot_h_u,
                        facecolor=fc, edgecolor="#e5e7eb", linewidth=0.6, zorder=1,
                    ))
                    ax.text(
                        s_idx + 0.5, prot_h_u / 2.0, p_cell["text"],
                        ha="center", va="center", fontsize=6.5, fontweight=fw,
                        color=tc, zorder=2,
                    )

                # Protein row right-margin tally
                prot_tally_txt = " | ".join(f"{h}/{n}" for h, n in block["protein_tally"])
                ax.text(
                    n_samples + 0.25, prot_h_u / 2.0, prot_tally_txt,
                    ha="left", va="center", fontsize=6.6, fontweight="bold",
                    color="#111827", clip_on=False,
                )

                # Peptide rows
                y_positions = [prot_h_u / 2.0]
                y_labels = [block["protein_row_label"]]
                if peps:
                    for r_idx, prow in enumerate(peps):
                        y0 = prot_h_u + r_idx
                        y_positions.append(y0 + 0.5)
                        y_labels.append(prow["label"])
                        for s_idx, cell in enumerate(prow["cells"]):
                            mode = cell["mode"]
                            sc = cell["score"]
                            txt = cell["text"]
                            if mode == "msms":
                                if sc is None:
                                    fc, tc, fw = "#3b82f6", "#ffffff", "normal"
                                elif (metric == "PEP" and sc < 0.001) or (metric == "Prob" and sc >= 0.99):
                                    fc, tc, fw = "#1d4ed8", "#ffffff", "bold"
                                elif (metric == "PEP" and sc < 0.01) or (metric == "Prob" and sc >= 0.95):
                                    fc, tc, fw = "#3b82f6", "#ffffff", "normal"
                                else:
                                    fc, tc, fw = "#bfdbfe", "#1e3a8a", "normal"
                            elif mode == "mbr":
                                fc, tc, fw = "#fde68a", "#92400e", "bold"
                            elif mode == "int_only":
                                fc, tc, fw = "#e2e8f0", "#475569", "normal"
                            else:
                                fc, tc, fw = "#ffffff", "#9ca3af", "normal"
                            ax.add_patch(Rectangle(
                                (s_idx, y0), 1.0, 1.0,
                                facecolor=fc, edgecolor="#e5e7eb", linewidth=0.6, zorder=1,
                            ))
                            if txt:
                                fsize = 5.1 if len(txt) >= 5 else (5.6 if n_samples > 30 else 6.1)
                                ax.text(
                                    s_idx + 0.5, y0 + 0.5, txt,
                                    ha="center", va="center", fontsize=fsize, fontweight=fw,
                                    color=tc, zorder=2,
                                )
                        pep_tally_txt = " | ".join(f"{h}/{n}" for h, n in prow["tally"])
                        ax.text(
                            n_samples + 0.25, y0 + 0.5, pep_tally_txt,
                            ha="left", va="center", fontsize=6.4, color="#374151", clip_on=False,
                        )
                else:
                    y_positions.append(prot_h_u + 0.5)
                    y_labels.append("(no clean canonical peptides mapped)")
                    ax.add_patch(Rectangle(
                        (0.0, prot_h_u), float(n_samples), 1.0,
                        facecolor="#f9fafb", edgecolor="#e5e7eb", linewidth=0.6, zorder=1,
                    ))
                    ax.text(
                        n_samples / 2.0, prot_h_u + 0.5, "No clean canonical peptides mapped",
                        ha="center", va="center", fontsize=7.0, style="italic", color="#6b7280", zorder=2,
                    )
                    empty_tally_txt = " | ".join(f"0/{grp['n']}" for grp in cohort_groups)
                    ax.text(
                        n_samples + 0.25, prot_h_u + 0.5, empty_tally_txt,
                        ha="left", va="center", fontsize=6.4, color="#6b7280", clip_on=False,
                    )

                # Horizontal divider under protein row, vertical cohort dividers, outer frame
                ax.axhline(prot_h_u, color="#111827", linewidth=1.6, zorder=4)
                for grp in cohort_groups[1:]:
                    ax.axvline(grp["start"], color="#111827", linewidth=1.4, zorder=4)
                ax.add_patch(Rectangle(
                    (0.0, 0.0), float(n_samples), y_total,
                    fill=False, edgecolor="#111827", linewidth=1.0, zorder=5,
                ))

                ax.set_yticks(y_positions)
                ax.set_yticklabels(y_labels, fontsize=6.8)
                tick_lbls = ax.get_yticklabels()
                if tick_lbls:
                    tick_lbls[0].set_fontweight("bold")
                    tick_lbls[0].set_fontsize(7.2)
                    if not peps and len(tick_lbls) > 1:
                        tick_lbls[1].set_style("italic")
                        tick_lbls[1].set_color("#6b7280")
                ax.tick_params(axis="y", length=0, pad=6)

            # Bottom 2-row plain-English legend
            prot_handles = [
                Patch(facecolor="#15803d", edgecolor="#111827", linewidth=0.4, label="Protein Yes (LFQ > 0)"),
                Patch(facecolor="#fecaca", edgecolor="#111827", linewidth=0.4, label="Protein No* (Raw > 0, dropped to LFQ = 0)"),
                Patch(facecolor="#f3f4f6", edgecolor="#9ca3af", linewidth=0.4, label="Protein No (not detected)"),
            ]
            pep_handles = [
                Patch(facecolor="#1d4ed8", edgecolor="#e5e7eb", linewidth=0.4, label="High conf. MS/MS (PEP < 0.001 / Prob ≥ 0.99)"),
                Patch(facecolor="#3b82f6", edgecolor="#e5e7eb", linewidth=0.4, label="Mod. conf. MS/MS (PEP < 0.01 / Prob ≥ 0.95)"),
                Patch(facecolor="#bfdbfe", edgecolor="#e5e7eb", linewidth=0.4, label="Lower conf. MS/MS"),
                Patch(facecolor="#fde68a", edgecolor="#d97706", linewidth=0.4, label="MBR transfer (no direct MS/MS)"),
                Patch(facecolor="#e2e8f0", edgecolor="#94a3b8", linewidth=0.4, label="Intensity only"),
            ]
            fig.legend(
                handles=prot_handles, loc="center",
                bbox_to_anchor=(0.5, 0.78 / fig_h), ncol=3, fontsize=7.0, frameon=False,
            )
            fig.legend(
                handles=pep_handles, loc="center",
                bbox_to_anchor=(0.5, 0.49 / fig_h), ncol=5, fontsize=6.6, frameon=False,
            )

            note_parts = [
                "Excludes sample_14 / sample_56.",
                "MaxQuant PEP = error chance (lower is better); FragPipe Prob = confidence 0–1 (higher is better).",
            ]
            if page["neg_ctrl_note"]:
                note_parts.append(page["neg_ctrl_note"] + ".")
            if page["excluded_peps"]:
                note_parts.append("Excluded/unmapped peptide(s): " + ", ".join(page["excluded_peps"]) + ".")
            missing_reasons = []
            for blk in blocks:
                if blk.get("missing_msms_score_cells"):
                    r_txt = blk.get("score_source_note") or "no matching sample score in evidence/psm tables"
                    tag = f"{blk['engine_label']}: {r_txt}"
                    if tag not in missing_reasons:
                        missing_reasons.append(tag)
            if missing_reasons:
                note_parts.append(
                    "'MS/MS' = direct MS/MS detected, per-sample score unavailable (" + "; ".join(missing_reasons) + ")."
                )
            fig.text(
                0.5, 0.14 / fig_h, "  ".join(note_parts),
                ha="center", va="bottom", fontsize=6.5, color="#4b5563", style="italic",
            )

            pdf.savefig(fig)
            png_path = out_dir / f"{target_gene}_Per_Sample_Peptide_Matrix_{exp}.png"
            fig.savefig(str(png_path), dpi=300)
            png_paths.append(png_path)
            plt.close(fig)

    return pdf_path, png_paths


# =============================================================================
# 10. ORCHESTRATOR
# =============================================================================
def _flatten_peptide_rows(datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ds in datasets:
        state = ds["per_sample_state"]
        cohorts = Counter(st["cohort"] for st in state.values() if not st["excluded"])
        n_gald = cohorts.get(COHORT_GALD, 0)
        n_ctrl = cohorts.get(COHORT_NORMAL, 0) + cohorts.get(COHORT_SPOUSE, 0)
        n_lb = sum(1 for st in state.values() if not st["excluded"] and st["is_lb"])
        for pr in ds["pep_records"]:
            hits = pr["sample_hits"]
            g_det = sum(1 for s in hits if s in state and not state[s]["excluded"] and not state[s]["is_lb"] and state[s]["group"] == COHORT_GALD)
            c_det = sum(1 for s in hits if s in state and not state[s]["excluded"] and not state[s]["is_lb"] and state[s]["group"] != COHORT_GALD)
            lb_det = sum(1 for s in hits if s in state and not state[s]["excluded"] and state[s]["is_lb"])
            msms_s = sum(1 for s, h in hits.items() if s in state and not state[s]["excluded"] and not state[s]["is_lb"] and h.get("msms"))
            mbr_s = sum(1 for s, h in hits.items() if s in state and not state[s]["excluded"] and not state[s]["is_lb"] and h.get("mbr"))
            out.append({
                "Experiment": pr["Experiment"],
                "Engine": pr["Engine"],
                "Peptide_Sequence": pr["Peptide_Sequence"],
                "Match_Reason": pr["Match_Reason"],
                "Coords_Ref": pr["Coords_Ref"],
                "In_Reference": pr["In_Reference"],
                "Length": pr["Length"],
                "Tryptic_Status": pr["Tryptic_Status"],
                "Missed_Cleavages": pr["Missed_Cleavages"],
                "Proteins": pr["Proteins"],
                "Genes": pr["Genes"],
                "Unique_Group": pr["Unique_Group"],
                "Unique_Protein": pr["Unique_Protein"],
                "Contaminant_Flag": pr["Contaminant_Flag"],
                "Reverse_Flag": pr["Reverse_Flag"],
                "Charges": pr["Charges"],
                "N_Cys": pr["n_cys"],
                "N_Met": pr["n_met"],
                "Acidic_Frac_DE": pr["acidic_frac"],
                "Score_or_Prob": pr["Score_or_Prob"],
                "PEP_or_Expect": pr["PEP_or_Expect"],
                "Score_Peer_Pct": pr["Score_Peer_Pct"],
                "PEP_Peer_Pct_LowerBetter": pr["PEP_Peer_Pct_LowerBetter"],
                "Total_MSMS_or_Spec": pr["Total_MSMS_or_Spec"],
                "GALD_Det": f"{g_det}/{n_gald}" if n_gald else "-",
                "Ctrl_Det": f"{c_det}/{n_ctrl}" if n_ctrl else "-",
                "LB_Det": f"{lb_det}/{n_lb}" if n_lb else "-",
                "Direct_MSMS_Samples": msms_s,
                "MBR_Only_Samples": mbr_s,
            })
    return out


def _collect_per_sample_rows(datasets: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_rows: list[dict[str, Any]] = []
    excluded_hits: list[dict[str, Any]] = []
    for ds in datasets:
        for s, st in ds["per_sample_state"].items():
            row = {
                "Experiment": ds["experiment"],
                "Engine": ds["engine"],
                "Sample": s,
                "Cohort": st["cohort"],
                "Excluded_From_Stats": st["excluded"],
                "Evidence_Class": st["evidence_class"],
                "Prot_LFQ_Pos": st["prot_lfq_pos"],
                "Prot_Log2_LFQ": st["prot_log2_lfq"],
                "Prot_Raw_Pos": st["prot_raw_pos"],
                "Prot_Log2_Raw": st["prot_log2_raw"],
                "Has_Direct_MSMS": st["has_direct_msms"],
                "Has_MBR_Only": st["has_mbr_only"],
                "Prot_MSMS_Count": st["prot_msms_count"],
                "N_Peps_All": st["n_peps_all"],
                "N_Peps_Direct_MSMS": st["n_peps_msms"],
                "N_Peps_MBR_Only": st["n_peps_mbr_only"],
                "Mean_Pep_Log2_Raw": st["mean_pep_log2_raw"],
                "Detected_Sequences": "; ".join(st["seqs_all"]) if st["seqs_all"] else "-",
            }
            all_rows.append(row)
            if st["excluded"] and (st["prot_raw_pos"] or st["n_peps_all"] > 0 or st["has_direct_msms"] or st["has_mbr_only"]):
                excluded_hits.append(row)
    return all_rows, excluded_hits


def _load_pkl_caches(cache_dir: Path) -> tuple[dict | None, dict | None]:
    mq_pkl = cache_dir / "mq_master_data.pkl"
    fp_pkl = cache_dir / "fp_imms_master_data.pkl"
    mq_data = pickle.load(open(mq_pkl, "rb")) if mq_pkl.exists() else None
    fp_data = pickle.load(open(fp_pkl, "rb")) if fp_pkl.exists() else None
    return mq_data, fp_data


def run_forensic_analysis(args: argparse.Namespace) -> int:
    target_gene = args.gene.strip().upper()
    if args.accessions:
        target_accs = {normalize_accession(a) for a in args.accessions.split(",") if a.strip()}
    else:
        target_accs = set(BUILTIN_ACCESSIONS.get(target_gene, []))

    ref_acc, ref_seq, ref_source = load_reference_sequence(
        target_gene,
        accessions=sorted(target_accs),
        fasta_path=args.fasta,
        sequence_override=args.sequence,
    )
    tryptic_peps, digest_summary = insilico_tryptic_digest(
        ref_seq, enzyme="trypsin_p", min_len=args.min_pep_len, max_len=args.max_pep_len
    )

    out_dir = Path(args.out_dir).expanduser() / f"{target_gene.lower()}_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).expanduser()
    mq_cache = fp_cache = None

    datasets: list[dict[str, Any]] = []
    fp_no_mbr_bases = [args.fp_no_mbr_base, "~/results/LFQ_no_MBR_IM-MS"]

    for spec in RUN_SPECS:
        exp = spec["experiment"]
        annot_path = _find_annotation_file(spec["annot_file"], args.annot_dir)
        if annot_path is None:
            print(f"[WARN] Annotation file not found for {exp}: {spec['annot_file']}")
            continue
        annot_map = load_annotation_map(annot_path)

        # MaxQuant (raw first, cache fallback)
        mq_dir = _find_mq_txt_dir(spec["mq_req_id"], args.mq_base)
        if mq_dir is not None:
            datasets.append(parse_raw_maxquant(
                mq_dir, annot_map, exp, target_gene, target_accs, ref_seq,
                digest_summary.get("observable_positions"), skip_psm_scan=args.skip_psm_scan,
            ))
        else:
            if mq_cache is None and cache_dir.exists():
                mq_cache, fp_cache = _load_pkl_caches(cache_dir)
            if mq_cache and spec["cache_mq_key"] in mq_cache:
                print(f"[WARN] {exp} MaxQuant raw not found; using PKL fallback.")
                entry = mq_cache[spec["cache_mq_key"]]
                datasets.append(parse_pkl_fallback(
                    entry.get("prot"), entry.get("pep"), annot_map, exp, "MaxQuant_MBR", target_gene, target_accs, ref_seq
                ))

        # FragPipe MBR
        fp_dir = _find_fp_dir([args.fp_base], [spec["fp_subdir"]])
        if fp_dir is not None:
            datasets.append(parse_raw_fragpipe(
                fp_dir, annot_map, exp, "FragPipe_MBR", target_gene, target_accs, ref_seq,
                skip_psm_scan=args.skip_psm_scan,
            ))
        else:
            if fp_cache is None and cache_dir.exists():
                _, fp_cache = _load_pkl_caches(cache_dir)
            if fp_cache and spec["cache_fp_key"] in fp_cache:
                print(f"[WARN] {exp} FragPipe MBR raw not found; using PKL fallback.")
                entry = fp_cache[spec["cache_fp_key"]]
                datasets.append(parse_pkl_fallback(
                    entry.get("prot"), entry.get("pep"), annot_map, exp, "FragPipe_MBR", target_gene, target_accs, ref_seq
                ))

        # FragPipe no-MBR (IP3 required, IP1/IP2 optional)
        fp_nm_dir = _find_fp_dir(fp_no_mbr_bases, spec["fp_no_mbr_subdirs"])
        if fp_nm_dir is not None:
            datasets.append(parse_raw_fragpipe(
                fp_nm_dir, annot_map, exp, "FragPipe_noMBR", target_gene, target_accs, ref_seq,
                skip_psm_scan=args.skip_psm_scan,
            ))

    if not datasets:
        print("[ERROR] No raw directories or PKL caches found for any IP experiment.")
        return 1

    # Aggregate analytical tables
    pg_rows = [r for d in datasets for r in d["pg_rows"]]
    cov_rows = [compute_coverage_row(d, ref_seq, digest_summary) for d in datasets]
    pep_rows = _flatten_peptide_rows(datasets)
    ev_rows = [r for d in datasets for r in d["evidence_summary"]]
    fisher_rows = [r for d in datasets for r in compute_fisher_and_mbr_rows(d)]
    per_sample_rows, excluded_hits = _collect_per_sample_rows(datasets)
    scorecard, verdict = evaluate_forensic_scorecard(pg_rows, cov_rows, pep_rows, ev_rows, fisher_rows, datasets)

    # Concise clinician-focused summary (default output)
    tables = _build_clinical_tables(datasets, pg_rows, cov_rows, pep_rows, fisher_rows)
    used_fallback = any(d["source_mode"] != "Raw" for d in datasets)
    summary_path = out_dir / f"{target_gene}_Clinical_Summary.md"
    render_clinical_markdown_report(
        summary_path, target_gene, ref_acc, len(ref_seq), tables, verdict, used_fallback=used_fallback
    )

    # Optional full TSV archive + verbose forensic report
    full_tsv = bool(getattr(args, "full_tsv", False))
    if full_tsv:
        write_tsv(out_dir / f"{target_gene}_01_protein_groups_and_scores.tsv", pg_rows)
        write_tsv(out_dir / f"{target_gene}_02_coverage_and_expectations.tsv", cov_rows)
        write_tsv(out_dir / f"{target_gene}_03_tryptic_observability_map.tsv", tryptic_peps)
        write_tsv(out_dir / f"{target_gene}_04_peptide_inventory.tsv", pep_rows)
        write_tsv(out_dir / f"{target_gene}_05_evidence_and_psm_details.tsv", ev_rows)
        write_tsv(out_dir / f"{target_gene}_06_msms_vs_mbr_and_fisher_sensitivity.tsv", fisher_rows)
        write_tsv(out_dir / f"{target_gene}_07_per_sample_evidence_matrix.tsv", per_sample_rows)
        write_tsv(out_dir / f"{target_gene}_08_scorecard_verdict.tsv", scorecard)
        report_path = out_dir / f"{target_gene}_Forensic_Report.md"
        render_markdown_report(
            report_path, target_gene, ref_acc, ref_source, digest_summary,
            datasets, pg_rows, cov_rows, pep_rows, ev_rows, fisher_rows, excluded_hits, scorecard, verdict,
        )

    # Per-sample × peptide evidence matrix (tables always; landscape PDF + PNGs unless --no-plots)
    matrix_pages = _build_per_sample_peptide_matrix_data(datasets, target_gene)
    _warn_missing_msms_scores(matrix_pages)
    matrix_tsv_path, matrix_md_path = write_per_sample_peptide_tables(
        out_dir, target_gene, ref_acc, len(ref_seq), matrix_pages
    )

    # Compact 2-panel clinician-ready figure & per-sample peptide matrix figure
    fig_base = out_dir / f"{target_gene}_Peptide_Evidence"
    made_fig = False
    matrix_pdf_path: Path | None = None
    matrix_png_paths: list[Path] = []
    if not args.no_plots:
        made_fig = render_diagnostic_figure(
            fig_base, target_gene, ref_acc, ref_seq, tryptic_peps, datasets, cov_rows, pep_rows
        )
        matrix_pdf_path, matrix_png_paths = render_per_sample_peptide_matrix_figure(
            out_dir, target_gene, ref_acc, len(ref_seq), matrix_pages
        )

    print_clinical_stdout(
        target_gene, ref_acc, len(ref_seq), tables, verdict,
        summary_path, fig_base if made_fig else None, full_tsv,
        matrix_md_path=matrix_md_path,
        matrix_tsv_path=matrix_tsv_path,
        matrix_pdf_path=matrix_pdf_path,
        matrix_png_paths=matrix_png_paths,
    )
    if not args.no_plots and not made_fig:
        print("  Figure skipped   : matplotlib unavailable")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clinician-focused peptide-to-protein validation summary for SKP1 or any --gene."
    )
    parser.add_argument("--gene", type=str, default="SKP1", help="Target gene symbol (default: SKP1)")
    parser.add_argument("--accessions", type=str, default="", help="Comma-separated UniProt accessions (auto-set for SKP1)")
    parser.add_argument("--fasta", type=str, default="", help="Optional FASTA path for reference sequence")
    parser.add_argument("--sequence", type=str, default="", help="Optional direct amino acid sequence override")
    parser.add_argument("--mq-base", type=str, default="~/DTU-GALD", help="Base directory for MaxQuant runs")
    parser.add_argument("--fp-base", type=str, default="~/results/LFQ_MBR_IM-MS", help="Base directory for FragPipe MBR runs")
    parser.add_argument("--fp-no-mbr-base", type=str, default="/home/local/s215065/results/LFQ_no_MBR_IM-MS", help="Base directory for FragPipe no-MBR runs")
    parser.add_argument("--annot-dir", type=str, default="", help="Optional override directory for experiment_annotation_*.tsv")
    parser.add_argument("--cache-dir", type=str, default="../cache_master_pipeline", help="Fallback PKL cache directory")
    parser.add_argument("--out-dir", type=str, default="../plots/mq_vs_fragpipe_comparison", help="Output base directory")
    parser.add_argument("--min-pep-len", type=int, default=7, help="Minimum tryptic peptide length (default: 7)")
    parser.add_argument("--max-pep-len", type=int, default=50, help="Maximum tryptic peptide length (default: 50)")
    parser.add_argument("--skip-psm-scan", action="store_true", help="Skip streaming scan of evidence.txt, msms.txt, combined_ion.tsv, psm.tsv")
    parser.add_argument("--no-plots", action="store_true", help="Skip PDF/PNG summary figure generation")
    parser.add_argument("--full-tsv", action="store_true", help="Also export the 8 full bioinformatic TSV tables and verbose forensic report")
    return parser


def main() -> int:
    return run_forensic_analysis(build_arg_parser().parse_args())


if __name__ == "__main__":
    sys.exit(main())