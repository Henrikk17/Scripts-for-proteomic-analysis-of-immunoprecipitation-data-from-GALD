#!/usr/bin/env python3
"""
Single-Page 2x3 PCA Overview Grid Across IP1-IP3 (MaxQuant vs. FragPipe).

Renders all 3 IP experiments as 6 crisp boxed panels on ONE PDF page (plus 300 DPI PNG
and a concise variance-explained TSV summary):
  - Row 1: MaxQuant  (IP1 | IP2 | IP3)
  - Row 2: FragPipe  (IP1 | IP2 | IP3)

Matches the active GALD pipeline's preprocessing:
  - Excludes sample_14 (IVIG-treated outlier) and sample_56 (paired negative control).
  - Resolves leading gene symbol (canonicalized UniProt accession fallback) and selects
    one representative protein group per feature (most valid detections, tie-broken by
    mean raw LFQ intensity).
  - Keeps protein groups detected in >= 50% of samples in at least one plotted cohort
    within each experiment.
  - Applies sample-wise left-shifted Perseus-style imputation on log2 LFQ intensities
    (downshift 1.8 SD, width 0.3 SD) followed by mean-centering prior to 2-component PCA.

Usage (from scripts/HPC_scripts/ or HPC data_analysis/ directory):
    python3 plot_pca_grid.py
    python3 plot_pca_grid.py --ellipses
    python3 plot_pca_grid.py --include-neg-ctrl --ellipses
    python3 plot_pca_grid.py --label-samples
"""

import argparse
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Force headless backend on HPC

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA

try:
    from adjustText import adjust_text
except ImportError:
    adjust_text = None

from helper_functions.master_data_handlers import (
    _select_representative_protein_groups,
    get_fragpipe_imms_datasets,
    get_maxquant_datasets,
    impute_perseus,
    resolve_feature_gene_ids,
)

# ==========================================
# CONFIGURATION & PALETTE
# ==========================================
CACHE_DIR = Path("../cache_master_pipeline")
OUT_DIR = Path("../plots/mq_vs_fragpipe_comparison")
DEFAULT_OUT_PREFIX = "PCA_All3Experiments_MQ_vs_FragPipe"
GLOBAL_SEED = 42
MIN_GROUP_FRAC = 0.5
EXCLUDED_SAMPLES = {"sample_14", "sample_56"}

COHORT_STYLE = {
    "GALD": {"color": "#C0392B", "marker": "o", "label": "GALD mothers"},
    "Healthy donor": {"color": "#2E86AB", "marker": "o", "label": "Unaffected mothers"},
    "GALD_spouse": {"color": "#2E8B57", "marker": "o", "label": "GALD spouses"},
    "GALD (LB)": {"color": "#E67E22", "marker": "D", "label": "GALD negative control"},
    "Non-GALD (LB)": {"color": "#7F8C8D", "marker": "D", "label": "Non-GALD negative control"},
}

ENGINE_ROWS = [
    ("MaxQuant", "MaxQuant"),
    ("FragPipe_IMMS", "FragPipe"),
]

EXP_COLS = [
    ("IP1", "IP1: GALD mothers vs. unaffected mothers", ["GALD", "Healthy donor"]),
    ("IP2", "IP2: GALD mothers vs. GALD spouses", ["GALD", "GALD_spouse"]),
    ("IP3", "IP3: All cohorts", ["GALD", "Healthy donor", "GALD_spouse"]),
]


# ==========================================
# COHORT & COMPLETENESS HELPERS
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
    if (
        "HEALTHY" in up
        or "DONOR" in up
        or "CTRL" in up
        or "NORMAL" in up
        or "UNAFFECTED" in up
    ):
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


def _group_min_obs(n_samples: int, min_group_frac: float = MIN_GROUP_FRAC) -> int:
    """Minimum valid detections required within a cohort (matches master_data_handlers.prep_wide_df)."""
    return max(2, int(math.ceil(n_samples * min_group_frac))) if n_samples > 0 else 0


def filter_multigroup_completeness(
    wide_raw: pd.DataFrame,
    cohort_samples: dict[str, list[str]],
    min_group_frac: float = MIN_GROUP_FRAC,
) -> pd.DataFrame:
    """Retain proteins detected in >= min_group_frac of samples in at least one cohort."""
    if wide_raw.empty or not cohort_samples:
        return pd.DataFrame()

    keep_mask = pd.Series(False, index=wide_raw.index)
    for s_list in cohort_samples.values():
        valid_cols = [s for s in s_list if s in wide_raw.columns]
        if not valid_cols:
            continue
        min_req = _group_min_obs(len(valid_cols), min_group_frac=min_group_frac)
        keep_mask = keep_mask | (wide_raw[valid_cols].notna().sum(axis=1) >= min_req)

    return wide_raw.loc[keep_mask].copy()


def _format_sample_label(sample_name: str) -> str:
    s_num = _extract_sample_num(sample_name)
    return f"S{s_num}" if s_num is not None else str(sample_name).replace("_", " ").strip()


def build_pca_matrix(
    prot_df: pd.DataFrame,
    active_cohorts: list[str],
    separate_lb: bool = False,
    min_group_frac: float = MIN_GROUP_FRAC,
    seed: int = GLOBAL_SEED,
) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, str]]:
    """
    Prepare a representative-PG, >= min_group_frac filtered, Perseus-imputed log2 LFQ matrix
    strictly for one (engine, experiment) panel.
    """
    if prot_df is None or prot_df.empty:
        return pd.DataFrame(), {}, {}

    quant_col = _get_quant_col(prot_df)
    df = prot_df.copy()
    df["Sample"] = df["Sample"].astype(str).str.strip()
    df = df[~df["Sample"].isin(EXCLUDED_SAMPLES)].copy()
    if df.empty:
        return pd.DataFrame(), {}, {}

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

    df = df[df["Cohort_Key"].isin(active_cohorts)].copy()
    if df.empty:
        return pd.DataFrame(), {}, {}

    uniq_meta = df[["Sample", "Cohort_Key"]].drop_duplicates("Sample")
    sample_to_cohort = dict(zip(uniq_meta["Sample"], uniq_meta["Cohort_Key"]))
    cohort_samples: dict[str, list[str]] = {}
    for c_key in active_cohorts:
        s_list = sorted(uniq_meta.loc[uniq_meta["Cohort_Key"] == c_key, "Sample"].tolist())
        if s_list:
            cohort_samples[c_key] = s_list

    df_clean = resolve_feature_gene_ids(df, inplace=False)
    df_clean = df_clean.dropna(subset=["Gene"]).copy()
    df_clean[quant_col] = pd.to_numeric(df_clean[quant_col], errors="coerce")

    wide_raw = _select_representative_protein_groups(df_clean, quant_col, sample_col="Sample")
    target_samples = [s for c_key in active_cohorts for s in cohort_samples.get(c_key, [])]
    target_samples = [s for s in target_samples if s in wide_raw.columns]
    if wide_raw.empty or not target_samples:
        return pd.DataFrame(), cohort_samples, sample_to_cohort

    wide_raw = wide_raw.reindex(columns=target_samples)
    wide_raw = wide_raw.where(wide_raw > 0).dropna(how="all", axis=0)

    wide_quant = filter_multigroup_completeness(wide_raw, cohort_samples, min_group_frac=min_group_frac)
    if wide_quant.empty:
        return pd.DataFrame(), cohort_samples, sample_to_cohort

    imputed_df = impute_perseus(wide_quant, seed=seed)
    return imputed_df, cohort_samples, sample_to_cohort


def compute_panel_pca(
    imputed_df: pd.DataFrame,
    seed: int = GLOBAL_SEED,
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Mean-center proteins across samples and fit a 2-component PCA."""
    if imputed_df is None or imputed_df.empty:
        return np.empty((0, 2)), np.array([0.0, 0.0]), [], 0

    clean_df = imputed_df.dropna(axis=0)
    if clean_df.shape[0] < 2 or clean_df.shape[1] < 2:
        return np.empty((0, 2)), np.array([0.0, 0.0]), [], 0

    sample_names = list(clean_df.columns)
    n_proteins = int(clean_df.shape[0])
    X = clean_df.T.to_numpy(dtype=float)
    X_centered = X - np.mean(X, axis=0, keepdims=True)

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X_centered)
    var_pct = pca.explained_variance_ratio_ * 100.0
    return coords, var_pct, sample_names, n_proteins


def _draw_cov_ellipse(ax, x: np.ndarray, y: np.ndarray, color: str, n_std: float = 1.52):
    """Draw a ~68% confidence covariance ellipse for a cohort cluster (when n >= 3)."""
    if len(x) < 3 or len(y) < 3:
        return
    cov = np.cov(x, y)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return
    eigvals, eigvecs = np.linalg.eigh(cov)
    if np.any(eigvals <= 1e-12):
        return
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    angle = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    width = 2.0 * n_std * float(np.sqrt(eigvals[0]))
    height = 2.0 * n_std * float(np.sqrt(eigvals[1]))
    ellipse = Ellipse(
        xy=(float(np.mean(x)), float(np.mean(y))),
        width=width,
        height=height,
        angle=angle,
        facecolor=color,
        edgecolor=color,
        alpha=0.10,
        linewidth=1.0,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(ellipse)


def _select_label_offsets(
    points: list[tuple[float, float]],
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
) -> list[tuple[float, float, str, str]]:
    """
    Pick clean non-centered label positions around each scatter dot, avoiding the
    axes border, top-left protein-count badge zone, other dots, and prior labels.
    """
    x0, x1 = x_lim
    y0, y1 = y_lim
    dx = max(x1 - x0, 1e-6)
    dy = max(y1 - y0, 1e-6)

    rx = 0.022 * dx
    ry = 0.028 * dy
    bw = 0.052 * dx
    bh = 0.048 * dy
    drx = 0.018 * dx
    dry = 0.022 * dy

    # Reserved top-left box for "n = ... proteins" badge
    badge_x1 = x0 + 0.44 * dx
    badge_y0 = y0 + 0.85 * dy

    candidates = [
        (rx, ry, "left", "bottom"),
        (-rx, ry, "right", "bottom"),
        (rx, -ry, "left", "top"),
        (-rx, -ry, "right", "top"),
        (0.0, ry * 1.15, "center", "bottom"),
        (0.0, -ry * 1.15, "center", "top"),
        (rx * 1.15, 0.0, "left", "center"),
        (-rx * 1.15, 0.0, "right", "center"),
    ]

    placed_boxes: list[tuple[float, float, float, float]] = []
    chosen: list[tuple[float, float, str, str]] = []

    def _box_overlap(a, b) -> bool:
        return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

    for px, py in points:
        best_score = None
        best_item = None
        best_box = None

        for ox, oy, ha, va in candidates:
            tx = px + ox
            ty = py + oy
            bx0 = tx if ha == "left" else (tx - bw if ha == "right" else tx - 0.5 * bw)
            bx1 = bx0 + bw
            by0 = ty if va == "bottom" else (ty - bh if va == "top" else ty - 0.5 * bh)
            by1 = by0 + bh
            box = (bx0, by0, bx1, by1)

            score = 0.0
            if bx0 < x0 or bx1 > x1 or by0 < y0 or by1 > y1:
                score += 1000.0
            if _box_overlap(box, (x0, badge_y0, badge_x1, y1)):
                score += 500.0
            for qx, qy in points:
                dot_box = (qx - drx, qy - dry, qx + drx, qy + dry)
                if _box_overlap(box, dot_box):
                    score += 20.0
            for prev_box in placed_boxes:
                if _box_overlap(box, prev_box):
                    score += 12.0

            if best_score is None or score < best_score:
                best_score = score
                best_item = (tx, ty, ha, va)
                best_box = box

        placed_boxes.append(best_box)
        chosen.append(best_item)

    return chosen


def _place_sample_labels(
    ax,
    coords: np.ndarray,
    sample_names: list[str],
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
):
    """Render legible, white-outlined sample labels offset cleanly outside dots."""
    points = [(float(coords[i, 0]), float(coords[i, 1])) for i in range(len(sample_names))]
    offsets = _select_label_offsets(points, x_lim, y_lim)
    stroke = [patheffects.withStroke(linewidth=2.4, foreground="white")]

    texts = []
    for s_name, (tx, ty, ha, va) in zip(sample_names, offsets):
        texts.append(
            ax.text(
                tx,
                ty,
                _format_sample_label(s_name),
                fontsize=8.0,
                color="#111827",
                ha=ha,
                va=va,
                path_effects=stroke,
                zorder=6,
            )
        )

    if adjust_text is not None and texts:
        try:
            adjust_text(
                texts,
                x=coords[:, 0],
                y=coords[:, 1],
                ax=ax,
                expand=(1.35, 1.45),
                force_points=(0.7, 0.9),
                arrowprops=dict(arrowstyle="-", color="#6b7280", lw=0.55),
            )
        except TypeError:
            adjust_text(
                texts,
                x=coords[:, 0],
                y=coords[:, 1],
                ax=ax,
                arrowprops=dict(arrowstyle="-", color="#6b7280", lw=0.55),
            )


# ==========================================
# FIGURE RENDERING
# ==========================================
def render_pca_grid(
    panel_results: dict[tuple[str, str], dict],
    exp_cols: list[tuple[str, str, list[str]]],
    include_neg_ctrl: bool = False,
    show_ellipses: bool = False,
    label_samples: bool = False,
) -> plt.Figure:
    """Render a single-page 2x3 boxed PCA overview (Row 1: MaxQuant; Row 2: FragPipe)."""
    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(15.0, 9.2),
        gridspec_kw={"wspace": 0.25, "hspace": 0.30},
    )

    fig.suptitle(
        "PCA across IP1–IP3 — MaxQuant vs. FragPipe",
        fontsize=15.0,
        fontweight="bold",
        y=0.968,
    )

    # Collect cohort order and representative sample counts for the shared legend
    legend_order = ["GALD", "Healthy donor", "GALD_spouse"]
    if include_neg_ctrl:
        legend_order += ["GALD (LB)", "Non-GALD (LB)"]

    observed_counts: dict[str, int] = {}
    for res in panel_results.values():
        for c_key, s_list in res["cohort_samples"].items():
            observed_counts[c_key] = max(observed_counts.get(c_key, 0), len(s_list))

    legend_handles = []
    for c_key in legend_order:
        if c_key not in observed_counts:
            continue
        style = COHORT_STYLE[c_key]
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker=style["marker"],
                color="w",
                markerfacecolor=style["color"],
                markeredgecolor="white",
                markeredgewidth=0.6,
                markersize=8.2,
                label=f"{style['label']} (n={observed_counts[c_key]})",
            )
        )

    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.535, 0.928),
            ncol=len(legend_handles),
            frameon=False,
            fontsize=9.4,
            columnspacing=1.6,
            handletextpad=0.45,
        )

    for row_idx, (eng_key, eng_label) in enumerate(ENGINE_ROWS):
        for col_idx, (exp_key, col_title, active_cohorts) in enumerate(exp_cols):
            ax = axes[row_idx, col_idx]
            res = panel_results[(eng_key, exp_key)]
            coords = res["coords"]
            var_pct = res["var_pct"]
            sample_names = res["sample_names"]
            sample_to_cohort = res["sample_to_cohort"]
            n_proteins = res["n_proteins"]

            # Full crisp 4-sided box border for every panel
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#4b5563")
                spine.set_linewidth(0.95)

            ax.axhline(0, color="#d1d5db", linestyle="--", linewidth=0.8, zorder=0)
            ax.axvline(0, color="#d1d5db", linestyle="--", linewidth=0.8, zorder=0)
            ax.grid(alpha=0.18, zorder=0)

            if coords.shape[0] >= 2:
                groups = np.array([sample_to_cohort.get(s, "Unknown") for s in sample_names])
                for c_key in active_cohorts:
                    mask = groups == c_key
                    if not np.any(mask):
                        continue
                    style = COHORT_STYLE[c_key]
                    x_vals = coords[mask, 0]
                    y_vals = coords[mask, 1]
                    if show_ellipses:
                        _draw_cov_ellipse(ax, x_vals, y_vals, style["color"])
                    ax.scatter(
                        x_vals,
                        y_vals,
                        s=58,
                        color=style["color"],
                        marker=style["marker"],
                        edgecolors="white",
                        linewidths=0.6,
                        alpha=0.86,
                        zorder=3,
                    )

                ax.autoscale_view()
                cur_x0, cur_x1 = ax.get_xlim()
                cur_y0, cur_y1 = ax.get_ylim()
                cur_dx = max(cur_x1 - cur_x0, 1e-6)
                cur_dy = max(cur_y1 - cur_y0, 1e-6)
                x_lim = (cur_x0 - 0.06 * cur_dx, cur_x1 + 0.06 * cur_dx)
                y_lim = (cur_y0 - 0.05 * cur_dy, cur_y1 + 0.18 * cur_dy)
                ax.set_xlim(*x_lim)
                ax.set_ylim(*y_lim)

                if label_samples:
                    _place_sample_labels(ax, coords, sample_names, x_lim, y_lim)

                ax.text(
                    0.03,
                    0.96,
                    f"n = {n_proteins:,} proteins",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7.8,
                    color="#4b5563",
                    bbox=dict(
                        boxstyle="round,pad=0.22",
                        facecolor="white",
                        edgecolor="#d1d5db",
                        alpha=0.92,
                        lw=0.6,
                    ),
                    zorder=5,
                )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "Insufficient data for PCA",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9.0,
                    color="#6b7280",
                    fontstyle="italic",
                )

            ax.set_xlabel(f"PC1 ({var_pct[0]:.1f}% variance)", fontsize=9.0, color="#1f2933")
            ax.set_ylabel(f"PC2 ({var_pct[1]:.1f}% variance)", fontsize=9.0, color="#1f2933")
            ax.tick_params(labelsize=7.8)

            if row_idx == 0:
                ax.set_title(col_title, fontsize=11.0, fontweight="bold", pad=10)

            if col_idx == 0:
                ax.text(
                    -0.24,
                    0.5,
                    eng_label,
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=12.5,
                    fontweight="bold",
                    color="#111111",
                )

    fig.subplots_adjust(left=0.09, right=0.985, top=0.855, bottom=0.075)
    return fig


def save_summary_tsv(panel_results: dict[tuple[str, str], dict], exp_cols: list[tuple[str, str, list[str]]], out_path: Path):
    rows = []
    for eng_key, eng_label in ENGINE_ROWS:
        for exp_key, _, _ in exp_cols:
            res = panel_results[(eng_key, exp_key)]
            pc1 = float(res["var_pct"][0]) if len(res["var_pct"]) > 0 else 0.0
            pc2 = float(res["var_pct"][1]) if len(res["var_pct"]) > 1 else 0.0
            rows.append({
                "Engine": eng_label,
                "Experiment": exp_key,
                "N_Samples": len(res["sample_names"]),
                "N_Proteins": int(res["n_proteins"]),
                "PC1_Var_Pct": round(pc1, 2),
                "PC2_Var_Pct": round(pc2, 2),
                "PC1_PC2_Total_Var_Pct": round(pc1 + pc2, 2),
            })
    pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)
    print(f"Saved PCA summary TSV: {out_path.resolve()}")


# ==========================================
# MAIN
# ==========================================
def main():
    parser = argparse.ArgumentParser(
        description="Render a single-page 2x3 PCA grid (Row 1: MaxQuant; Row 2: FragPipe; Columns: IP1-IP3)."
    )
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="Path to cache_master_pipeline directory.")
    parser.add_argument("--out-dir", default=str(OUT_DIR), help="Output directory for PDF, PNG, and TSV.")
    parser.add_argument("--out-prefix", default=DEFAULT_OUT_PREFIX, help="Output filename prefix.")
    parser.add_argument(
        "--min-group-frac",
        type=float,
        default=MIN_GROUP_FRAC,
        help="Minimum fraction of samples in at least one cohort with valid detections (default: 0.5).",
    )
    parser.add_argument("--seed", type=int, default=GLOBAL_SEED, help="Random seed for imputation and PCA.")
    parser.add_argument(
        "--include-neg-ctrl",
        action="store_true",
        help="Include IP3 matched negative control samples in the IP3 PCA boxes.",
    )
    parser.add_argument(
        "--ellipses",
        action="store_true",
        help="Draw ~68%% covariance ellipses around each cohort cluster.",
    )
    parser.add_argument(
        "--label-samples",
        action="store_true",
        help="Annotate individual sample IDs (e.g., S1, S2) inside each box.",
    )
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_cols = list(EXP_COLS)
    if args.include_neg_ctrl:
        exp_cols[2] = (
            "IP3",
            "IP3: All cohorts & negative controls",
            ["GALD", "Healthy donor", "GALD_spouse", "GALD (LB)", "Non-GALD (LB)"],
        )

    print("Loading cached MaxQuant and FragPipe datasets...")
    mq_all = get_maxquant_datasets(cache_dir)
    fp_all = get_fragpipe_imms_datasets(cache_dir)

    raw_sources = {
        ("MaxQuant", "IP1"): mq_all["run4_no_LB"]["prot"],
        ("MaxQuant", "IP2"): mq_all["run5_no_LB"]["prot"],
        ("MaxQuant", "IP3"): (
            mq_all["run6_with_LB"]["prot"] if args.include_neg_ctrl else mq_all["run6_no_LB"]["prot"]
        ),
        ("FragPipe_IMMS", "IP1"): fp_all["run4"]["prot"],
        ("FragPipe_IMMS", "IP2"): fp_all["run5"]["prot"],
        ("FragPipe_IMMS", "IP3"): (
            fp_all["run6_with_LB"]["prot"] if args.include_neg_ctrl else fp_all["run6_no_LB"]["prot"]
        ),
    }

    panel_results: dict[tuple[str, str], dict] = {}
    for eng_key, eng_label in ENGINE_ROWS:
        for exp_key, _, active_cohorts in exp_cols:
            is_ip3_with_ctrl = exp_key == "IP3" and args.include_neg_ctrl
            imputed_df, cohort_samples, sample_to_cohort = build_pca_matrix(
                raw_sources[(eng_key, exp_key)],
                active_cohorts=active_cohorts,
                separate_lb=is_ip3_with_ctrl,
                min_group_frac=args.min_group_frac,
                seed=args.seed,
            )
            coords, var_pct, sample_names, n_proteins = compute_panel_pca(imputed_df, seed=args.seed)
            print(
                f"  [{eng_label:8s} | {exp_key}] "
                f"samples={len(sample_names):2d}, proteins={n_proteins:4d}, "
                f"PC1={var_pct[0]:.1f}%, PC2={var_pct[1]:.1f}%"
            )
            panel_results[(eng_key, exp_key)] = {
                "coords": coords,
                "var_pct": var_pct,
                "sample_names": sample_names,
                "cohort_samples": cohort_samples,
                "sample_to_cohort": sample_to_cohort,
                "n_proteins": n_proteins,
            }

    fig = render_pca_grid(
        panel_results=panel_results,
        exp_cols=exp_cols,
        include_neg_ctrl=args.include_neg_ctrl,
        show_ellipses=args.ellipses,
        label_samples=args.label_samples,
    )

    pdf_path = out_dir / f"{args.out_prefix}.pdf"
    png_path = out_dir / f"{args.out_prefix}.png"
    tsv_path = out_dir / f"{args.out_prefix}_Summary.tsv"

    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    save_summary_tsv(panel_results, exp_cols, tsv_path)
    print(f"Saved PDF (1 page): {pdf_path.resolve()}")
    print(f"Saved PNG (300 DPI): {png_path.resolve()}")


if __name__ == "__main__":
    main()
