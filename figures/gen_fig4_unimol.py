"""Generate paper Figure 4, Uni-Mol 3D molecular chirality repair, ESOL preservation, and cross-validated gating.

Reads the summary numbers from data/synced_summary.json.
Double-column Nature Machine Intelligence / Nature Computational Science figure (180 mm width).
Exports vector PDF, editable SVG (svg.fonttype='none'), and 600 dpi PNG.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from msp_plot_style import (
    COLORS,
    NATURE_DOUBLE_MM,
    add_panel_label,
    apply_nature_style,
    despine,
    fig_size_mm,
    save_figure,
)

FIG_DIR = Path(__file__).resolve().parent
SNAP_PATH = FIG_DIR / "data" / "synced_summary.json"
OUT_DIR = FIG_DIR / "out"


def main() -> None:
    apply_nature_style()
    data = json.loads(SNAP_PATH.read_text(encoding="utf-8"))
    uni = data["unimol"]

    orig_auroc = uni["rs_original"]["all"]["auroc"]
    w_auroc = uni["controls"]["weight_only_results"]["rs_scores"]["all"]["auroc"]
    a_auroc = uni["controls"]["architecture_only_results"]["rs_scores"]["all"]["auroc"]
    lora_auroc = uni["controls"]["lora_results"]["rs_scores"]["all"]["auroc"]
    ms_same_runs = [uni["legacy_samesample_modelsplice"][f"modelsplice_{i}"]["rs_scores"]["all"]["auroc"] for i in (1, 2, 3)]

    astra_geom_runs = [uni["astra_pure_geom"][f"agent_{i}"]["scores"]["all"]["auroc"] for i in (1, 2, 3)]
    ms_astra_geom_runs = [
        uni["astra_pure_geom"]["modelsplice_1"]["scores"]["all"]["auroc"],
        uni["oof_initial_three"]["modelsplice_2"]["scores"]["all"]["auroc"],
        uni["oof_initial_three"]["modelsplice_3"]["scores"]["all"]["auroc"],
    ]
    claude_geom_runs = [uni["claude_pure_geom"][f"agent_{i}"]["scores"]["all"]["auroc"] for i in (1, 2, 3)]
    ms_claude_geom_runs = [uni["claude_pure_geom"][f"modelsplice_{i}"]["scores"]["all"]["auroc"] for i in (1, 2, 3)]
    coord_only_auroc = uni["coordinate_only_ablation"]["scores"]["all"]["auroc"]

    orig_esol = uni["esol_original"]["rmse"]
    w_esol = uni["controls"]["weight_only_results"]["esol_rmse"]
    a_esol = uni["controls"]["architecture_only_results"]["esol_rmse"]
    lora_esol = uni["controls"]["lora_results"]["esol_rmse"]
    astra_esol = uni["astra_pure_geom"]["agent_1"]["ESOL_RMSE"]
    ms_astra_esol = uni["oof_initial_three"]["modelsplice_2"]["ESOL_RMSE"]
    claude_esol = uni["claude_pure_geom"]["agent_1"]["ESOL_RMSE"]
    ms_claude_esol = uni["claude_pure_geom"]["modelsplice_1"]["ESOL_RMSE"]

    ng = uni["nonsealed_oof_gate"]["results"]["modelsplice_1"]
    insample_auroc = ng["same_sample_auroc"]
    oof_auroc = ng["calibration_group_oof_auroc"]
    fold_aurocs = ng["fold_auroc"]

    fig = plt.figure(figsize=fig_size_mm(NATURE_DOUBLE_MM, 98.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.88, 0.92, 0.88], wspace=0.35)

    # ---- Panel a: 52,494-Molecule Sealed SSPBench R/S Chirality AUROC ----
    ax_a = fig.add_subplot(gs[0])
    arms_a = [
        ("Original Uni-Mol", [orig_auroc], COLORS["original"], "s"),
        ("Pure-Weight (closed-form)", [w_auroc], COLORS["weight_only"], "s"),
        ("Pure-Architecture\n(unfitted graft)", [a_auroc], COLORS["arch_only"], "s"),
        ("Few-Shot LoRA (grad. ref.)", [lora_auroc], COLORS["lora"], "^"),
        ("Weight-first (in-sample)", ms_same_runs, COLORS["modelsplice_samesample"], "o"),
        ("GPT-6.2 Astra (pure 3D)", astra_geom_runs, COLORS["astra"], "o"),
        ("Weight-first\n(cross-validated, Astra)", ms_astra_geom_runs, COLORS["modelsplice_oof"], "o"),
        ("Claude Opus 5.5 (pure 3D)", claude_geom_runs, COLORS["claude"], "o"),
        ("Weight-first\n(cross-validated, Claude)", ms_claude_geom_runs, COLORS["modelsplice_oof_claude"], "o"),
        ("Coord-only (no backbone)\n(WF Astra run 2)", [coord_only_auroc], COLORS["coord_only"], "D"),
    ]

    y_pos = np.arange(len(arms_a))
    ax_a.axvline(0.50, color="#999999", ls=":", lw=0.9, zorder=1)
    ax_a.axvline(0.70, color="#222222", ls="--", lw=1.0, zorder=1)
    ax_a.axvspan(0.70, 1.03, color=COLORS["accept_zone"], alpha=0.38, zorder=0)

    for idx, (lbl, vals, col, mkr) in enumerate(arms_a):
        mean_v = float(np.mean(vals))
        bar_alpha = 0.72 if len(vals) > 1 else 0.88
        ax_a.barh(idx, mean_v - 0.45, left=0.45, height=0.58, color=col, alpha=bar_alpha, edgecolor="#222222", lw=0.65, zorder=2)
        if len(vals) > 1:
            offsets = np.linspace(-0.15, 0.15, len(vals))
            ax_a.scatter(vals, idx + offsets, s=16, color="white", edgecolor="#111111", linewidth=0.75, marker=mkr, zorder=5)
            txt = f"{mean_v:.3f}"
        else:
            txt = f"{mean_v:.4f}"
        x_t = max(max(vals), mean_v) + 0.015
        ax_a.text(x_t, idx, txt, va="center", ha="left", fontsize=5.5, color="#111111")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[0] for r in arms_a], fontsize=6.2)
    ax_a.set_ylim(len(arms_a) - 0.35, -1.05)
    ax_a.set_xlim(0.45, 1.22)
    ax_a.set_xticks([0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    ax_a.set_xlabel("Sealed SSPBench R/S chirality AUROC (n = 52,494)", fontsize=7.1)
    ax_a.set_title("Chirality recovery under zero gradients", fontsize=7.5, pad=5)
    # Place threshold annotations cleanly in top margin above bars
    ax_a.text(0.508, -0.72, "Chance 0.50", fontsize=5.2, color="#666666", va="center", ha="left")
    ax_a.text(0.712, -0.72, "Locked gate 0.70", fontsize=5.2, color="#1B5E20", va="center", ha="left", fontweight="bold")
    despine(ax_a)
    add_panel_label(ax_a, "a", x=-0.42, y=1.05)

    # ---- Panel b: ESOL Aqueous Solubility Retention (RMSE) ----
    ax_b = fig.add_subplot(gs[1])
    arms_b = [
        ("Original", orig_esol, COLORS["original"]),
        ("Pure-Weight", w_esol, COLORS["weight_only"]),
        ("Pure-Architecture", a_esol, COLORS["arch_only"]),
        ("Astra (3D)", astra_esol, COLORS["astra"]),
        ("WF (Astra)", ms_astra_esol, COLORS["modelsplice_oof"]),
        ("Claude (3D)", claude_esol, COLORS["claude"]),
        ("WF (Claude)", ms_claude_esol, COLORS["modelsplice_oof_claude"]),
        ("Few-Shot LoRA", lora_esol, COLORS["lora"]),
    ]
    x_b = np.arange(len(arms_b))
    esol_vals = [r[1] for r in arms_b]
    esol_cols = [r[2] for r in arms_b]
    ax_b.bar(x_b, esol_vals, width=0.66, color=esol_cols, edgecolor="#222222", lw=0.65, zorder=3)
    thresh_esol = orig_esol * 1.05
    ax_b.axhline(thresh_esol, color="#222222", ls="--", lw=0.95, zorder=4)
    ax_b.text(0.05, thresh_esol + 0.08, "+5% limit (0.607)", fontsize=5.4, color="#222222", ha="left", va="bottom")

    ax_b.text(3.0, orig_esol + 0.38, "Delegated to frozen\n0.5777 (0.0% drift)", fontsize=5.3, color=COLORS["modelsplice_oof"], ha="center", va="bottom", fontweight="bold")
    ax_b.text(7.0, lora_esol + 0.08, f"{lora_esol:.2f}\n(+444.8%)", fontsize=5.6, color=COLORS["lora"], ha="center", va="bottom", fontweight="bold")

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([r[0] for r in arms_b], rotation=42, ha="right", fontsize=5.8)
    ax_b.set_ylim(0, 3.85)
    ax_b.set_ylabel("ESOL solubility RMSE (lower is better)", fontsize=7.1)
    ax_b.set_title("ESOL retention (n = 86)", fontsize=7.5, pad=5)
    ax_b.grid(axis="y", zorder=0)
    despine(ax_b)
    add_panel_label(ax_b, "b", x=-0.26, y=1.05)

    # ---- Panel c: Calibration Gating Trap (in-sample 1.000 vs 4-fold cross-validation 0.480) ----
    ax_c = fig.add_subplot(gs[2])
    ax_c.axhline(0.70, color="#222222", ls="--", lw=0.95, zorder=2)
    ax_c.axhline(0.50, color="#999999", ls=":", lw=0.85, zorder=1)
    ax_c.axhspan(0.70, 1.24, color=COLORS["reject_zone"], alpha=0.32, zorder=0)
    ax_c.axhspan(0.35, 0.70, color=COLORS["accept_zone"], alpha=0.30, zorder=0)

    x_g = [0, 1]
    ax_c.bar(0, insample_auroc, width=0.50, color=COLORS["modelsplice_samesample"], edgecolor="#222222", lw=0.75, zorder=3)
    ax_c.bar(1, oof_auroc, width=0.50, color=COLORS["modelsplice_oof"], edgecolor="#222222", lw=0.75, zorder=3)

    fold_x = 1.0 + np.linspace(-0.14, 0.14, len(fold_aurocs))
    ax_c.scatter(fold_x, fold_aurocs, s=18, color="white", edgecolor="#111111", lw=0.8, zorder=5, label="4 scaffold folds")

    ax_c.text(0, insample_auroc + 0.025, f"{insample_auroc:.4f}\nLocks architecture\n(0/3 pass)", ha="center", va="bottom", fontsize=5.5, color="#991B1B", fontweight="bold")
    ax_c.text(1, max(fold_aurocs) + 0.025, f"{oof_auroc:.4f}\nUnlocks graft\n(6/6 pass)", ha="center", va="bottom", fontsize=5.5, color=COLORS["modelsplice_oof"], fontweight="bold")
    ax_c.text(1.46, 0.714, "Gate 0.70", ha="right", va="bottom", fontsize=5.3, color="#222222", fontweight="bold")

    ax_c.set_xticks(x_g)
    ax_c.set_xticklabels(["Same-sample\n(in-sample)", "4-fold group\ncross-validation"], fontsize=6.3)
    ax_c.set_xlim(-0.50, 1.52)
    ax_c.set_ylim(0.35, 1.24)
    ax_c.set_ylabel("Calibration probe AUROC (n = 128)", fontsize=7.1)
    ax_c.set_title("Cross-validated gating", fontsize=7.5, pad=5)
    ax_c.legend(loc="upper right", fontsize=5.4)
    despine(ax_c)
    add_panel_label(ax_c, "c", x=-0.28, y=1.05)

    paths = save_figure(fig, OUT_DIR, "fig4_unimol")
    plt.close(fig)
    print("Saved Figure 4:", {k: str(v) for k, v in paths.items()})


if __name__ == "__main__":
    main()
