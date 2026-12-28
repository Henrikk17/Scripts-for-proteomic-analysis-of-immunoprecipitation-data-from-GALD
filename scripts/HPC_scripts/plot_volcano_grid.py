#!/usr/bin/env python3
"""
Single-Page 2x4 Volcano Plot Overview Grid Across IP1-IP3 (MaxQuant vs. FragPipe).

Renders all four pairwise comparisons across both search engines as 8 crisp boxed
panels on ONE PDF page (plus 300 DPI PNG and a concise summary TSV):
  - Row 1: MaxQuant  (IP1 | IP2 | IP3_mother | IP3_spouse)
  - Row 2: FragPipe  (IP1 | IP2 | IP3_mother | IP3_spouse)

Matches the active GALD pipeline statistics verbatim:
  - Excludes sample_14 (IVIG-treated outlier) and sample_56 (paired negative control).
  - Resolves leading gene symbol (canonicalized UniProt accession fallback) and selects
    one representative protein group per feature via prep_wide_df.
  - Runs Bioconductor limma (lmFit + eBayes trend) via run_limma_r directly on
    un-imputed, observed log2 LFQ intensities (proteins detected in >= 2 samples/group).
  - Displays BH-adjusted limma p-values as p_adj (or unadjusted p with --raw-p) and
    effect size as log2FC (GALD minus control).

Usage (from scripts/HPC_scripts/ or HPC data_analysis/ directory):
    python3 plot_volcano_grid.py
    python3 plot_volcano_grid.py --top-up 8 --top-down 4
    python3 plot_volcano_grid.py --highlight C4BPA CP CAT SKP1
    python3 plot_volcano_grid.py --raw-p
"""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Force headless backend on HPC

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

try:
    from adjustText import adjust_text
except ImportError:
    adjust_text = None

from helper_functions.master_analytical_modules import run_limma_r
from helper_functions.master_data_handlers import (
    get_fragpipe_imms_datasets,
    get_maxquant_datasets,
    prep_wide_df,
)

# ==========================================
# CONFIGURATION & PALETTE
# ==========================================
CACHE_DIR = Path("../cache_master_pipeline")
OUT_DIR = Path("../plots/mq_vs_fragpipe_comparison")
DEFAULT_OUT_PREFIX = "Volcano_All3Experiments_MQ_vs_FragPipe"
RSCRIPT_BIN = "Rscript"
P_CUTOFF = 0.05
LOG2FC_CUTOFF = 1.0
MIN_OBS_PER_GROUP = 2
EXCLUDED_SAMPLES = {"sample_14", "sample_56"}

COLOR_UP = "#C0392B"
COLOR_DOWN = "#2E86AB"
COLOR_NS = "#B8C0CC"
COLOR_HIGHLIGHT = "#D97706"

ENGINE_ROWS = [
    ("MaxQuant", "MaxQuant"),
    ("FragPipe_IMMS", "FragPipe"),
]

COMPARISON_COLS = [
    ("IP1", "IP1\nGALD vs. unaffected mothers", "GALD", "Healthy donor"),
    ("IP2", "IP2\nGALD vs. GALD spouses", "GALD", "GALD_spouse"),
    ("IP3_mother", "IP3 (mother control)\nGALD vs. unaffected mothers", "GALD", "Healthy donor"),
    ("IP3_spouse", "IP3 (spouse control)\nGALD vs. GALD spouses", "GALD", "GALD_spouse"),
]


# ==========================================
# DIFFERENTIAL ABUNDANCE COMPUTATION
# ==========================================
def compute_volcano_table(
    prot_df: pd.DataFrame,
    g_case: str,
    g_ctrl: str,
    use_padj: bool = True,
    p_cutoff: float = P_CUTOFF,
    fc_cutoff: float = LOG2FC_CUTOFF,
    min_obs_per_group: int = MIN_OBS_PER_GROUP,
    rscript_bin: str = RSCRIPT_BIN,
) -> dict:
    """Run observed-only limma differential abundance analysis for one panel."""
    empty_res = {
        "df": pd.DataFrame(),
        "n_gald": 0,
        "n_ctrl": 0,
        "n_tested": 0,
        "n_up": 0,
        "n_down": 0,
        "top_up_genes": [],
    }
    if prot_df is None or prot_df.empty:
        return empty_res

    df = prot_df.copy()
    if "Sample" in df.columns:
        df["Sample"] = df["Sample"].astype(str).str.strip()
        df = df[~df["Sample"].isin(EXCLUDED_SAMPLES)].copy()
    if df.empty:
        return empty_res

    _, wide_pres, c_samps, k_samps, _ = prep_wide_df(df, g_case, g_ctrl)
    if wide_pres.empty or len(c_samps) < 2 or len(k_samps) < 2:
        empty_res["n_gald"] = len(c_samps)
        empty_res["n_ctrl"] = len(k_samps)
        return empty_res

    v_df = run_limma_r(
        wide_pres,
        c_samps,
        k_samps,
        min_obs_per_group=min_obs_per_group,
        rscript_bin=rscript_bin,
    )
    if v_df.empty:
        empty_res["n_gald"] = len(c_samps)
        empty_res["n_ctrl"] = len(k_samps)
        return empty_res

    stat_col = "FDR" if use_padj else "p_value"
    v_df = v_df.copy()
    v_df["stat_val"] = pd.to_numeric(v_df[stat_col], errors="coerce")
    v_df["Log2FC"] = pd.to_numeric(v_df["Log2FC"], errors="coerce")
    v_df = v_df.dropna(subset=["Gene", "Log2FC", "stat_val"]).copy()
    v_df["neg_log10_p"] = -np.log10(np.clip(v_df["stat_val"].to_numpy(dtype=float), 1e-300, 1.0))

    conditions = [
        (v_df["stat_val"] < p_cutoff) & (v_df["Log2FC"] >= fc_cutoff),
        (v_df["stat_val"] < p_cutoff) & (v_df["Log2FC"] <= -fc_cutoff),
    ]
    v_df["Direction"] = np.select(conditions, ["up", "down"], default="ns")

    up_df = v_df[v_df["Direction"] == "up"].sort_values(
        by=["stat_val", "Log2FC"], ascending=[True, False]
    )
    down_df = v_df[v_df["Direction"] == "down"].sort_values(
        by=["stat_val", "Log2FC"], ascending=[True, True]
    )

    return {
        "df": v_df,
        "n_gald": len(c_samps),
        "n_ctrl": len(k_samps),
        "n_tested": int(len(v_df)),
        "n_up": int(len(up_df)),
        "n_down": int(len(down_df)),
        "top_up_genes": up_df["Gene"].astype(str).head(10).tolist(),
    }


# ==========================================
# AXIS LIMITS & COLLISION-AWARE LABELING
# ==========================================
def _compute_volcano_limits(
    x_vals,
    y_vals,
    thresh_y: float,
    fc_cutoff: float = LOG2FC_CUTOFF,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Compute symmetric x-limits and y-limits with guaranteed top headspace so corner
    badges never overlap scatter points and the significance threshold line is visible.
    """
    xs = [float(x) for x in x_vals if math.isfinite(float(x))]
    ys = [float(y) for y in y_vals if math.isfinite(float(y))]

    max_abs_x = max(2.5, fc_cutoff * 1.5)
    if xs:
        max_abs_x = max(max_abs_x, max(abs(x) for x in xs) * 1.12)

    y_max_data = max(thresh_y * 1.15, 1.8)
    if ys:
        y_max_data = max(y_max_data, max(ys))

    y_top = y_max_data * 1.24
    y_bot = -0.04 * y_top
    return (-max_abs_x, max_abs_x), (y_bot, y_top)


def _select_volcano_label_offsets(
    points: list[tuple[float, float]],
    directions: list[str],
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
) -> list[tuple[float, float, str, str]]:
    """
    Place gene labels cleanly outside their scatter dots, preferring outward positions
    and avoiding the axes box, both top corner badge zones, other dots, and prior labels.
    """
    x0, x1 = x_lim
    y0, y1 = y_lim
    dx = max(x1 - x0, 1e-6)
    dy = max(y1 - y0, 1e-6)

    rx = 0.025 * dx
    ry = 0.028 * dy
    bw = 0.145 * dx
    bh = 0.056 * dy
    drx = 0.018 * dx
    dry = 0.022 * dy

    # Reserved top-left ("n = ... tested") and top-right ("↑ ... GALD | ↓ ... Ctrl") badge zones
    tl_badge = (x0, y0 + 0.85 * dy, x0 + 0.36 * dx, y1)
    tr_badge = (x1 - 0.44 * dx, y0 + 0.85 * dy, x1, y1)

    right_first = [
        (rx, ry, "left", "bottom"),
        (rx, -ry, "left", "top"),
        (rx * 1.25, 0.0, "left", "center"),
        (-rx, ry, "right", "bottom"),
        (-rx, -ry, "right", "top"),
        (-rx * 1.25, 0.0, "right", "center"),
        (0.0, ry * 1.25, "center", "bottom"),
        (0.0, -ry * 1.25, "center", "top"),
    ]
    left_first = [
        (-rx, ry, "right", "bottom"),
        (-rx, -ry, "right", "top"),
        (-rx * 1.25, 0.0, "right", "center"),
        (rx, ry, "left", "bottom"),
        (rx, -ry, "left", "top"),
        (rx * 1.25, 0.0, "left", "center"),
        (0.0, ry * 1.25, "center", "bottom"),
        (0.0, -ry * 1.25, "center", "top"),
    ]

    placed_boxes: list[tuple[float, float, float, float]] = []
    chosen: list[tuple[float, float, str, str]] = []

    def _box_overlap(a, b) -> bool:
        return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

    for (px, py), direction in zip(points, directions):
        if direction == "up" or (direction == "highlight" and px >= 0.0):
            candidates = right_first
        else:
            candidates = left_first

        best_score = None
        best_item = None
        best_box = None

        for cand_idx, (ox, oy, ha, va) in enumerate(candidates):
            tx = px + ox
            ty = py + oy
            bx0 = tx if ha == "left" else (tx - bw if ha == "right" else tx - 0.5 * bw)
            bx1 = bx0 + bw
            by0 = ty if va == "bottom" else (ty - bh if va == "top" else ty - 0.5 * bh)
            by1 = by0 + bh
            box = (bx0, by0, bx1, by1)

            score = 0.1 * cand_idx
            if bx0 < x0 or bx1 > x1 or by0 < y0 or by1 > y1:
                score += 1000.0
            if _box_overlap(box, tl_badge) or _box_overlap(box, tr_badge):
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


def _place_volcano_labels(
    ax,
    label_rows: list[dict],
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    all_x=None,
    all_y=None,
):
    """Render readable white-outlined gene labels offset outside dots with optional adjustText."""
    if not label_rows:
        return

    points = [(float(r["x"]), float(r["y"])) for r in label_rows]
    directions = [str(r["role"]) for r in label_rows]
    offsets = _select_volcano_label_offsets(points, directions, x_lim, y_lim)
    stroke = [patheffects.withStroke(linewidth=2.3, foreground="white")]

    role_colors = {
        "up": "#922B21",
        "down": "#1F618D",
        "highlight": "#111827",
    }

    texts = []
    for row, (tx, ty, ha, va) in zip(label_rows, offsets):
        role = str(row["role"])
        texts.append(
            ax.text(
                tx,
                ty,
                str(row["gene"]),
                fontsize=7.6,
                fontweight="bold" if role == "highlight" else "normal",
                color=role_colors.get(role, "#111827"),
                ha=ha,
                va=va,
                path_effects=stroke,
                zorder=6,
            )
        )

    if adjust_text is not None and texts:
        pts_x = np.array([p[0] for p in points], dtype=float)
        pts_y = np.array([p[1] for p in points], dtype=float)
        try:
            adjust_text(
                texts,
                x=pts_x,
                y=pts_y,
                ax=ax,
                expand=(1.25, 1.35),
                force_points=(0.55, 0.75),
                arrowprops=dict(arrowstyle="-", color="#6b7280", lw=0.5),
            )
        except TypeError:
            adjust_text(
                texts,
                x=pts_x,
                y=pts_y,
                ax=ax,
                arrowprops=dict(arrowstyle="-", color="#6b7280", lw=0.5),
            )


def _select_panel_label_rows(
    v_df: pd.DataFrame,
    top_up: int,
    top_down: int,
    highlight_genes: list[str],
) -> list[dict]:
    """Select top GALD-enriched, top control-enriched, and highlighted genes to label."""
    if v_df is None or v_df.empty:
        return []

    selected: list[dict] = []
    seen: set[str] = set()
    hl_set = {g.strip() for g in (highlight_genes or []) if g.strip()}

    # Always include user-highlighted genes present in this panel
    if hl_set:
        hl_df = v_df[v_df["Gene"].astype(str).isin(hl_set)].sort_values("stat_val", ascending=True)
        for _, r in hl_df.iterrows():
            gene = str(r["Gene"])
            if gene not in seen:
                seen.add(gene)
                selected.append({"gene": gene, "x": float(r["Log2FC"]), "y": float(r["neg_log10_p"]), "role": "highlight"})

    if top_up > 0:
        up_df = v_df[v_df["Direction"] == "up"].sort_values(
            by=["stat_val", "Log2FC"], ascending=[True, False]
        ).head(top_up)
        for _, r in up_df.iterrows():
            gene = str(r["Gene"])
            if gene not in seen:
                seen.add(gene)
                selected.append({"gene": gene, "x": float(r["Log2FC"]), "y": float(r["neg_log10_p"]), "role": "up"})

    if top_down > 0:
        down_df = v_df[v_df["Direction"] == "down"].sort_values(
            by=["stat_val", "Log2FC"], ascending=[True, True]
        ).head(top_down)
        for _, r in down_df.iterrows():
            gene = str(r["Gene"])
            if gene not in seen:
                seen.add(gene)
                selected.append({"gene": gene, "x": float(r["Log2FC"]), "y": float(r["neg_log10_p"]), "role": "down"})

    return selected


# ==========================================
# FIGURE RENDERING
# ==========================================
def render_volcano_grid(
    panel_results: dict[tuple[str, str], dict],
    use_padj: bool = True,
    p_cutoff: float = P_CUTOFF,
    fc_cutoff: float = LOG2FC_CUTOFF,
    top_up: int = 6,
    top_down: int = 3,
    highlight_genes: list[str] | None = None,
) -> plt.Figure:
    """Render a single-page 2x4 boxed volcano plot grid (Row 1: MaxQuant; Row 2: FragPipe)."""
    hl_genes = [g.strip() for g in (highlight_genes or []) if g.strip()]
    hl_set = set(hl_genes)
    thresh_y = -math.log10(max(p_cutoff, 1e-300))

    fig, axes = plt.subplots(
        nrows=2,
        ncols=4,
        figsize=(18.5, 10.2),
        gridspec_kw={"wspace": 0.19, "hspace": 0.34},
    )

    fig.suptitle(
        "Differential Protein Abundance Across IP1–IP3 — MaxQuant vs. FragPipe",
        fontsize=15.5,
        fontweight="bold",
        y=0.972,
    )

    p_label_plain = "p_adj" if use_padj else "p"
    fc_str = f"{fc_cutoff:g}"
    p_str = f"{p_cutoff:g}"
    legend_handles = [
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=COLOR_UP,
            markeredgecolor="white", markeredgewidth=0.5, markersize=8.0,
            label=f"Enriched in GALD (log₂FC ≥ {fc_str}, {p_label_plain} < {p_str})",
        ),
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=COLOR_DOWN,
            markeredgecolor="white", markeredgewidth=0.5, markersize=8.0,
            label=f"Enriched in control (log₂FC ≤ −{fc_str}, {p_label_plain} < {p_str})",
        ),
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=COLOR_NS,
            markeredgecolor="white", markeredgewidth=0.5, markersize=7.5,
            label="Not significant",
        ),
        Line2D(
            [0], [0], color="#6b7280", linestyle="--", linewidth=1.2,
            label=f"Cutoffs (|log₂FC| = {fc_str}, {p_label_plain} = {p_str})",
        ),
    ]
    if hl_genes:
        legend_handles.append(
            Line2D(
                [0], [0], marker="D", color="w", markerfacecolor=COLOR_HIGHLIGHT,
                markeredgecolor="#111827", markeredgewidth=0.8, markersize=7.8,
                label="Highlighted proteins",
            )
        )

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.530, 0.932),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=9.2,
        columnspacing=1.5,
        handletextpad=0.45,
    )

    y_axis_label = r"$-\log_{10}(p_{\mathrm{adj}})$" if use_padj else r"$-\log_{10}(p)$"

    for row_idx, (eng_key, eng_label) in enumerate(ENGINE_ROWS):
        for col_idx, (comp_key, col_title, _, _) in enumerate(COMPARISON_COLS):
            ax = axes[row_idx, col_idx]
            res = panel_results[(eng_key, comp_key)]
            v_df = res["df"]

            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#4b5563")
                spine.set_linewidth(0.95)

            ax.grid(alpha=0.16, zorder=0)

            if v_df is not None and not v_df.empty:
                ns_df = v_df[v_df["Direction"] == "ns"]
                down_df = v_df[v_df["Direction"] == "down"]
                up_df = v_df[v_df["Direction"] == "up"]

                ax.scatter(
                    ns_df["Log2FC"], ns_df["neg_log10_p"],
                    s=14, color=COLOR_NS, alpha=0.45, linewidths=0, zorder=1,
                )
                ax.scatter(
                    down_df["Log2FC"], down_df["neg_log10_p"],
                    s=26, color=COLOR_DOWN, alpha=0.84, edgecolors="white", linewidths=0.35, zorder=2,
                )
                ax.scatter(
                    up_df["Log2FC"], up_df["neg_log10_p"],
                    s=28, color=COLOR_UP, alpha=0.88, edgecolors="white", linewidths=0.35, zorder=3,
                )

                if hl_set:
                    hl_df = v_df[v_df["Gene"].astype(str).isin(hl_set)]
                    if not hl_df.empty:
                        ax.scatter(
                            hl_df["Log2FC"], hl_df["neg_log10_p"],
                            s=64, color=COLOR_HIGHLIGHT, marker="D",
                            edgecolors="#111827", linewidths=0.8, zorder=4,
                        )

                x_lim, y_lim = _compute_volcano_limits(
                    v_df["Log2FC"].to_numpy(dtype=float),
                    v_df["neg_log10_p"].to_numpy(dtype=float),
                    thresh_y=thresh_y,
                    fc_cutoff=fc_cutoff,
                )
                ax.set_xlim(*x_lim)
                ax.set_ylim(*y_lim)

                # Reference zero line and significance cutoffs
                ax.axvline(0.0, color="#e5e7eb", linestyle="-", linewidth=0.7, zorder=0)
                ax.axvline(fc_cutoff, color="#9ca3af", linestyle="--", linewidth=0.85, zorder=0)
                ax.axvline(-fc_cutoff, color="#9ca3af", linestyle="--", linewidth=0.85, zorder=0)
                ax.axhline(thresh_y, color="#6b7280", linestyle="--", linewidth=0.85, zorder=0)

                label_rows = _select_panel_label_rows(v_df, top_up=top_up, top_down=top_down, highlight_genes=hl_genes)
                _place_volcano_labels(
                    ax,
                    label_rows=label_rows,
                    x_lim=x_lim,
                    y_lim=y_lim,
                    all_x=v_df["Log2FC"].to_numpy(dtype=float),
                    all_y=v_df["neg_log10_p"].to_numpy(dtype=float),
                )

                ax.text(
                    0.03,
                    0.96,
                    f"n = {res['n_tested']:,} tested",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7.6,
                    color="#374151",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#d1d5db", alpha=0.92, lw=0.6),
                    zorder=5,
                )
                ax.text(
                    0.97,
                    0.96,
                    f"↑ {res['n_up']} GALD  |  ↓ {res['n_down']} Ctrl",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=7.5,
                    color="#374151",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#d1d5db", alpha=0.92, lw=0.6),
                    zorder=5,
                )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "Insufficient data for limma",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9.0,
                    color="#6b7280",
                    fontstyle="italic",
                )

            ax.tick_params(labelsize=7.8)
            ax.set_xlabel(r"$\log_2\mathrm{FC}$ (GALD vs. control)", fontsize=8.8, color="#1f2933", labelpad=3)
            if col_idx == 0:
                ax.set_ylabel(y_axis_label, fontsize=9.2, color="#1f2933")
                ax.text(
                    -0.25,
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

            ax.text(
                0.5,
                -0.165,
                col_title,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=10.0,
                fontweight="bold",
                color="#111111",
                linespacing=1.15,
            )

    fig.subplots_adjust(left=0.072, right=0.988, top=0.885, bottom=0.110)
    return fig


def save_summary_tsv(
    panel_results: dict[tuple[str, str], dict],
    use_padj: bool,
    out_path: Path,
):
    stat_mode = "p_adj" if use_padj else "p"
    rows = []
    for eng_key, eng_label in ENGINE_ROWS:
        for comp_key, _, _, _ in COMPARISON_COLS:
            res = panel_results[(eng_key, comp_key)]
            rows.append({
                "Engine": eng_label,
                "Comparison": comp_key,
                "Stat_Mode": stat_mode,
                "N_GALD": int(res["n_gald"]),
                "N_Ctrl": int(res["n_ctrl"]),
                "N_Tested": int(res["n_tested"]),
                "N_Up_GALD": int(res["n_up"]),
                "N_Down_Ctrl": int(res["n_down"]),
                "Top_GALD_Enriched_Genes": ", ".join(res["top_up_genes"]),
            })
    pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)
    print(f"Saved Volcano summary TSV: {out_path.resolve()}")


# ==========================================
# MAIN
# ==========================================
def main():
    parser = argparse.ArgumentParser(
        description="Render a single-page 2x4 volcano plot grid (Row 1: MaxQuant; Row 2: FragPipe; 4 pairwise comparisons across IP1-IP3)."
    )
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="Path to cache_master_pipeline directory.")
    parser.add_argument("--out-dir", default=str(OUT_DIR), help="Output directory for PDF, PNG, and TSV.")
    parser.add_argument("--out-prefix", default=DEFAULT_OUT_PREFIX, help="Output filename prefix.")
    parser.add_argument("--rscript", default=RSCRIPT_BIN, help="Path or command name for Rscript.")
    parser.add_argument("--p-cutoff", type=float, default=P_CUTOFF, help="Significance threshold (default: 0.05).")
    parser.add_argument("--fc-cutoff", type=float, default=LOG2FC_CUTOFF, help="Absolute log2FC cutoff (default: 1.0).")
    parser.add_argument("--min-obs", type=int, default=MIN_OBS_PER_GROUP, help="Minimum observed samples per group for limma (default: 2).")
    parser.add_argument("--raw-p", action="store_true", help="Plot unadjusted p-value instead of BH-adjusted p_adj.")
    parser.add_argument("--top-up", type=int, default=6, help="Number of top GALD-enriched gene labels per panel (default: 6).")
    parser.add_argument("--top-down", type=int, default=3, help="Number of top control-enriched gene labels per panel (default: 3).")
    parser.add_argument("--highlight", nargs="+", default=None, help="Optional gene symbol(s) to highlight and label in every panel where tested.")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_padj = not args.raw_p

    print("Loading cached MaxQuant and FragPipe datasets...")
    mq_all = get_maxquant_datasets(cache_dir)
    fp_all = get_fragpipe_imms_datasets(cache_dir)

    raw_sources = {
        ("MaxQuant", "IP1"): mq_all["run4_no_LB"]["prot"],
        ("MaxQuant", "IP2"): mq_all["run5_no_LB"]["prot"],
        ("MaxQuant", "IP3_mother"): mq_all["run6_no_LB"]["prot"],
        ("MaxQuant", "IP3_spouse"): mq_all["run6_no_LB"]["prot"],
        ("FragPipe_IMMS", "IP1"): fp_all["run4"]["prot"],
        ("FragPipe_IMMS", "IP2"): fp_all["run5"]["prot"],
        ("FragPipe_IMMS", "IP3_mother"): fp_all["run6_no_LB"]["prot"],
        ("FragPipe_IMMS", "IP3_spouse"): fp_all["run6_no_LB"]["prot"],
    }

    stat_lbl = "p_adj" if use_padj else "p"
    print(f"Running observed-only limma ({stat_lbl} < {args.p_cutoff:g}, |log2FC| >= {args.fc_cutoff:g})...")
    panel_results: dict[tuple[str, str], dict] = {}
    for eng_key, eng_label in ENGINE_ROWS:
        for comp_key, _, g_case, g_ctrl in COMPARISON_COLS:
            res = compute_volcano_table(
                raw_sources[(eng_key, comp_key)],
                g_case=g_case,
                g_ctrl=g_ctrl,
                use_padj=use_padj,
                p_cutoff=args.p_cutoff,
                fc_cutoff=args.fc_cutoff,
                min_obs_per_group=args.min_obs,
                rscript_bin=args.rscript,
            )
            print(
                f"  [{eng_label:8s} | {comp_key:10s}] "
                f"n={res['n_tested']:4d} tested | up={res['n_up']:3d} | down={res['n_down']:3d}"
            )
            panel_results[(eng_key, comp_key)] = res

    fig = render_volcano_grid(
        panel_results=panel_results,
        use_padj=use_padj,
        p_cutoff=args.p_cutoff,
        fc_cutoff=args.fc_cutoff,
        top_up=args.top_up,
        top_down=args.top_down,
        highlight_genes=args.highlight,
    )

    pdf_path = out_dir / f"{args.out_prefix}.pdf"
    png_path = out_dir / f"{args.out_prefix}.png"
    tsv_path = out_dir / f"{args.out_prefix}_Summary.tsv"

    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    save_summary_tsv(panel_results, use_padj=use_padj, out_path=tsv_path)
    print(f"Saved PDF (1 page): {pdf_path.resolve()}")
    print(f"Saved PNG (300 DPI): {png_path.resolve()}")


if __name__ == "__main__":
    main()
