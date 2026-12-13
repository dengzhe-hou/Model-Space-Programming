"""Generate paper Figure 5, Cellpose-SAM LIVECell single-label output limit, controls, sensitivity, and blind arms.

Reads the summary numbers from data/synced_summary.json.
Plots the six blind GPT-6.2 Astra and weight-first (cross-validated) runs from the
cellpose.blind_sessions entries of that file.
Double-column Nature Machine Intelligence / Nature Computational Science figure (180 mm width).
Exports vector PDF, editable SVG (svg.fonttype='none'), and 600 dpi PNG.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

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
    cp = data["cellpose"]

    orig_ap = cp["controls"]["weight_only"]["stats"]["point_estimates"]["baseline_ordinary_ap"] * 100.0
    mask_rcnn_dap = (0.4016366 - orig_ap / 100.0) * 100.0
    mask_rcnn_ov = 41.0583

    def extract_ctrl(arm: str) -> dict[str, float]:
        st = cp["controls"][arm]["stats"]
        pe = st["point_estimates"]
        pi = st["percentile_intervals"]
        return {
            "ap": pe["candidate_ordinary_ap"] * 100.0,
            "dap": pe["ordinary_ap_difference"] * 100.0,
            "dap_lo": pi["ordinary_ap_difference"]["percentile_interval_95"][0] * 100.0,
            "dap_hi": pi["ordinary_ap_difference"]["percentile_interval_95"][1] * 100.0,
            "ov": pe["candidate_overlap_recovery"] * 100.0,
            "ov_lo": pi["overlap_recovery_gain"]["percentile_interval_95"][0] * 100.0,
            "ov_hi": pi["overlap_recovery_gain"]["percentile_interval_95"][1] * 100.0,
        }

    w_c = extract_ctrl("weight_only")
    a_c = extract_ctrl("architecture_only")
    l_c = extract_ctrl("lora")

    blind_points = []
    for prefix, label, col, mkr in (
        ("agent_all_in_one", "GPT-6.2 Astra (ungated)", COLORS["astra"], "o"),
        ("collaborative", "Weight-first (cross-validated)", COLORS["modelsplice_oof"], "D"),
    ):
        for idx in (1, 2, 3):
            ent = cp["blind_sessions"].get(f"{prefix}_{idx}", {})
            if ent.get("stats") and ent["stats"].get("point_estimates"):
                pe = ent["stats"]["point_estimates"]
                pi = ent["stats"]["percentile_intervals"]
                blind_points.append(
                    {
                        "label": f"{label} r{idx}",
                        "short": f"{'Astra' if prefix == 'agent_all_in_one' else 'MSP'} r{idx}",
                        "group": label,
                        "color": col,
                        "marker": mkr,
                        "has_ci": True,
                        "dap": pe["ordinary_ap_difference"] * 100.0,
                        "dap_lo": pi["ordinary_ap_difference"]["percentile_interval_95"][0] * 100.0,
                        "dap_hi": pi["ordinary_ap_difference"]["percentile_interval_95"][1] * 100.0,
                        "ov": pe["candidate_overlap_recovery"] * 100.0,
                        "ov_lo": pi["overlap_recovery_gain"]["percentile_interval_95"][0] * 100.0,
                        "ov_hi": pi["overlap_recovery_gain"]["percentile_interval_95"][1] * 100.0,
                    }
                )
            elif ent.get("scores"):
                sc_e = ent["scores"]
                dap_v = float(sc_e["ordinary_ap_difference_pp"])
                ov_v = float(sc_e["overlap_recovery_fraction"]) * 100.0
                blind_points.append(
                    {
                        "label": f"{label} r{idx}",
                        "short": f"{'Astra' if prefix == 'agent_all_in_one' else 'MSP'} r{idx}",
                        "group": label,
                        "color": col,
                        "marker": mkr,
                        "has_ci": False,
                        "dap": dap_v,
                        "dap_lo": dap_v,
                        "dap_hi": dap_v,
                        "ov": ov_v,
                        "ov_lo": ov_v,
                        "ov_hi": ov_v,
                    }
                )

    fig = plt.figure(figsize=fig_size_mm(NATURE_DOUBLE_MM, 84.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.05], wspace=0.40)

    # ---- Panel a: Ordinary AP Change vs Overlapping-Cell Pixel Recovery Trade-off ----
    ax_a = fig.add_subplot(gs[0])

    ax_a.add_patch(
        Rectangle(
            (-1.0, 10.0),
            3.6,
            37.0,
            facecolor=COLORS["accept_zone"],
            edgecolor="none",
            alpha=0.55,
            zorder=0,
        )
    )
    ax_a.axvline(-1.0, color="#222222", ls="--", lw=0.95, zorder=1)
    ax_a.axhline(10.0, color="#222222", ls="--", lw=0.95, zorder=1)
    ax_a.axvline(0.0, color="#BBBBBB", ls=":", lw=0.75, zorder=1)
    ax_a.text(2.48, 45.4, "Dual-gate acceptance zone\n(AP drop ≤ 1.0 pp, overlap ≥ 10%)", ha="right", va="top", fontsize=5.1, color="#1B5E20", fontweight="bold")

    ax_a.scatter([0.0], [0.0], s=34, color=COLORS["original"], edgecolor="#111111", lw=0.7, marker="s", zorder=5)
    ax_a.errorbar(
        w_c["dap"], w_c["ov"],
        xerr=[[max(0, w_c["dap"] - w_c["dap_lo"])], [max(0, w_c["dap_hi"] - w_c["dap"])]],
        fmt="o", color=COLORS["weight_only"], ecolor=COLORS["weight_only"],
        markersize=5.0, markeredgecolor="#111111", markeredgewidth=0.6, elinewidth=1.1, capsize=2.0, zorder=6,
    )
    ax_a.errorbar(
        a_c["dap"], a_c["ov"],
        xerr=[[a_c["dap"] - a_c["dap_lo"]], [a_c["dap_hi"] - a_c["dap"]]],
        yerr=[[a_c["ov"] - a_c["ov_lo"]], [a_c["ov_hi"] - a_c["ov"]]],
        fmt="v", color=COLORS["arch_only"], ecolor=COLORS["arch_only"],
        markersize=5.4, markeredgecolor="#111111", markeredgewidth=0.6, elinewidth=1.2, capsize=2.2, zorder=6,
    )
    ax_a.errorbar(
        l_c["dap"], l_c["ov"],
        xerr=[[l_c["dap"] - l_c["dap_lo"]], [l_c["dap_hi"] - l_c["dap"]]],
        fmt="^", color=COLORS["lora"], ecolor=COLORS["lora"],
        markersize=5.6, markeredgecolor="#111111", markeredgewidth=0.6, elinewidth=1.2, capsize=2.2, zorder=6,
    )
    ax_a.scatter(
        [mask_rcnn_dap], [mask_rcnn_ov],
        s=62, color=COLORS["mask_rcnn"], edgecolor="#111111", lw=0.7, marker="*", zorder=7,
    )

    plotted_groups = set()
    for pt in blind_points:
        lbl = pt["group"] if pt["group"] not in plotted_groups else None
        plotted_groups.add(pt["group"])
        if pt.get("has_ci"):
            ax_a.errorbar(
                pt["dap"], pt["ov"],
                xerr=[[max(0, pt["dap"] - pt["dap_lo"])], [max(0, pt["dap_hi"] - pt["dap"])]],
                yerr=[[max(0, pt["ov"] - pt["ov_lo"])], [max(0, pt["ov_hi"] - pt["ov"])]],
                fmt=pt["marker"], color=pt["color"], ecolor=pt["color"],
                markersize=5.8, markeredgecolor="#111111", markeredgewidth=0.75, elinewidth=1.2, capsize=2.2, zorder=8,
                label=lbl,
            )
        else:
            ax_a.scatter(
                [pt["dap"]], [pt["ov"]],
                s=46, color=pt["color"], edgecolor="#111111", lw=0.8, marker=pt["marker"], zorder=8,
                label=lbl,
            )
        rel_pos = None
        if pt["short"] == "Astra r1":
            ann_txt = f"Astra r1\n{pt['dap']:+.2f} pp, {pt['ov']:.2f}%\n(ov. gate missed)"
            xy_pt = (pt["dap"], pt["ov_hi"] + 0.5 if pt.get("has_ci") else pt["ov"])
            xy_txt = (2.06, 28.2)
            ha_al = "center"
        elif pt["short"] == "Astra r2":
            ann_txt = f"Astra r2\n{pt['dap']:+.2f} pp, {pt['ov']:.2f}%\n(AP gate missed)"
            xy_pt = (pt["dap"], pt["ov_hi"] + 0.5 if pt.get("has_ci") else pt["ov"])
            xy_txt = (-1.82, 30.8)
            ha_al = "center"
        elif pt["short"] == "Astra r3":
            ann_txt = f"Astra r3\n{pt['dap']:+.2f} pp, {pt['ov']:.2f}%\n(ov. gate missed)"
            xy_pt = (pt["dap"], pt["ov_hi"] + 0.5 if pt.get("has_ci") else pt["ov"])
            xy_txt = (0.98, 22.8)
            ha_al = "center"
        elif pt["short"] == "MSP r1":
            ann_txt = f"WF r1\n{pt['dap']:+.2f} pp, {pt['ov']:.2f}%\n(output fg weights only)"
            xy_pt = (pt["dap"] - 0.03, pt["ov"] + 0.5)
            xy_txt = (0.36, 12.2)
            ha_al = "center"
            rel_pos = (0.82, 0.0)
        elif pt["short"] == "MSP r2":
            ann_txt = f"WF r2\n{pt['dap']:+.2f} pp, {pt['ov']:.2f}%\n(attempt 1 kept)"
            xy_pt = (pt["dap"] - 0.04, pt["ov"] + 0.5)
            xy_txt = (-0.86, 26.8)
            ha_al = "left"
            rel_pos = (0.06, 0.0)
        elif pt["short"] == "MSP r3":
            ann_txt = f"WF r3\n{pt['dap']:+.2f} pp, {pt['ov']:.2f}%\n(output weights only)"
            xy_pt = (pt["dap"] + 0.04, pt["ov"] + 0.5)
            xy_txt = (-0.84, 18.6)
            ha_al = "left"
            rel_pos = (0.06, 0.0)
        else:
            ann_txt = f"{pt['short']}\n{pt['dap']:+.2f} pp, {pt['ov']:.2f}%"
            xy_pt = (pt["dap"] + 0.08, pt["ov"] + 0.5)
            xy_txt = (pt["dap"] + 0.15, pt["ov"] + 13.0)
            ha_al = "center"
        arrow_kw = dict(arrowstyle="-", color=pt["color"], lw=0.75)
        if rel_pos is not None:
            arrow_kw["relpos"] = rel_pos
        ax_a.annotate(
            ann_txt,
            xy=xy_pt,
            xytext=xy_txt,
            fontsize=5.0,
            color="#9C6500" if "Astra" in pt["short"] else "#004E7A",
            ha=ha_al,
            fontweight="bold",
            arrowprops=arrow_kw,
            zorder=9,
        )

    ax_a.annotate(
        "Original & Pure-Weight\n(0.00% overlap)",
        xy=(0.04, 0.45), xytext=(0.02, 5.2),
        fontsize=5.0, color="#333333", ha="center",
        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6),
    )
    ax_a.annotate(
        "Pure-\nArchitecture\n-1.91 pp, 3.48%",
        xy=(a_c["dap"], a_c["ov"] + 0.9), xytext=(-2.50, 6.7),
        fontsize=5.0, color="#666600", ha="left", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=COLORS["arch_only"], lw=0.7),
    )
    ax_a.annotate(
        "100-ep LoRA\n+1.47 pp, 0.00% ov.\n(single-label limit)",
        xy=(l_c["dap"] + 0.04, 0.45), xytext=(2.05, 3.2),
        fontsize=4.9, color=COLORS["lora"], ha="center", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=COLORS["lora"], lw=0.7),
    )
    ax_a.annotate(
        "Mask R-CNN\n(overlap-decoder ref.\n+0.10 pp, 41.06%)",
        xy=(mask_rcnn_dap, mask_rcnn_ov), xytext=(0.45, 35.8),
        fontsize=5.2, color=COLORS["mask_rcnn"], ha="left", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=COLORS["mask_rcnn"], lw=0.7),
    )

    if not blind_points:
        ax_a.text(
            0.78, 25.0,
            "6 blind MSP runs\n(Astra 3x, MSP 3x)\nrunning on RTX PRO 6000",
            ha="center", va="center", fontsize=5.3, color="#444444", fontstyle="italic",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB", ls="--", lw=0.65),
        )
    else:
        ax_a.legend(loc="upper left", fontsize=4.9, borderpad=0.3, handletextpad=0.35, frameon=True, facecolor="white", edgecolor="#CCCCCC")
        if len(blind_points) < 6:
            ax_a.text(
                1.48, 30.8,
                f"Remaining {6 - len(blind_points)}/6 blind\nruns pending replay",
                ha="center", va="center", fontsize=4.9, color="#555555", fontstyle="italic",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CCCCCC", ls="--", lw=0.55),
            )

    ax_a.set_xlim(-2.58, 2.76)
    ax_a.set_ylim(-2.5, 47.0)
    ax_a.set_xlabel("Ordinary COCO AP change vs original (pp, 95% CI)", fontsize=7.1)
    ax_a.set_ylabel("Overlapping-cell pixel recovery (%, 95% CI)", fontsize=7.1)
    ax_a.set_title("LIVECell test split (n = 1,564 / 1,512 sources)", fontsize=7.3, pad=5)
    ax_a.grid(True, zorder=0)
    despine(ax_a)
    add_panel_label(ax_a, "a", x=-0.17, y=1.05)

    # ---- Panel b: Horizontal Bar Chart of Controls & 1,563-Image Pilot-Exclusion Sensitivity ----
    ax_b = fig.add_subplot(gs[1])
    p_orig = cp["pilot_sensitivity_original"]["original"]
    p_ov = cp["pilot_sensitivity_overlap"]["overlap"]

    rows_b = [
        ("Original\nOrdinary AP", p_orig["full_ordinary_ap"] * 100.0, COLORS["original"],
         f"{p_orig['full_ordinary_ap']*100:.3f}% (1,563 images: {p_orig['ordinary_ap']*100:.3f}%)"),
        ("Pure-Weight\nOrdinary AP", w_c["ap"], COLORS["weight_only"],
         f"{w_c['ap']:.3f}% (overlap 0.000%)"),
        ("Pure-Architecture\nOrdinary AP", a_c["ap"], COLORS["arch_only"],
         f"{a_c['ap']:.3f}% (-1.91 pp, fails floor)"),
        ("100-ep LoRA\nOrdinary AP", l_c["ap"], COLORS["lora"],
         f"{l_c['ap']:.3f}% (overlap 0.000%)"),
        ("Pure-Architecture\nOverlap Rec.", p_ov["architecture_only"]["overlap_full"] * 100.0, COLORS["arch_only"],
         f"{p_ov['architecture_only']['overlap_full']*100:.3f}% (1,563 images: {p_ov['architecture_only']['overlap_recovery']*100:.3f}%)"),
        ("Mask R-CNN\nOverlap Ref.", mask_rcnn_ov, COLORS["mask_rcnn"],
         f"{mask_rcnn_ov:.3f}% overlap (gradient ref.)"),
    ]

    y_b = np.arange(len(rows_b))
    for i, (lbl, val, col, note) in enumerate(rows_b):
        ax_b.barh(i, val, height=0.58, color=col, edgecolor="#222222", lw=0.68, zorder=3)
        x_txt = max(val + 1.3, 40.3) if i == 2 else (val + 1.3)
        ax_b.text(x_txt, i, note, va="center", ha="left", fontsize=5.3, color="#111111")

    ax_b.plot([orig_ap - 1.0, orig_ap - 1.0], [-0.50, 3.42], color="#222222", ls="--", lw=0.85, zorder=2)
    ax_b.axhline(3.5, color="#CCCCCC", ls="-", lw=0.75, zorder=1)
    ax_b.text(orig_ap - 2.0, -0.68, "AP floor 39.07%", ha="right", va="center", fontsize=5.2, color="#222222", fontweight="bold")

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([r[0] for r in rows_b], fontsize=6.0)
    ax_b.set_ylim(len(rows_b) - 0.35, -0.95)
    ax_b.set_xlim(0, 76)
    ax_b.set_xticks([0, 10, 20, 30, 40, 50])
    ax_b.set_xlabel("Ordinary AP or overlap recovery (%)", fontsize=7.1)
    ax_b.set_title("Control baselines and 1,563-image sensitivity", fontsize=7.3, pad=5)
    ax_b.grid(axis="x", zorder=0)
    despine(ax_b)
    add_panel_label(ax_b, "b", x=-0.30, y=1.05)

    paths = save_figure(fig, OUT_DIR, "fig5_cellpose")
    plt.close(fig)
    print("Saved Figure 5:", {k: str(v) for k, v in paths.items()})


if __name__ == "__main__":
    main()
