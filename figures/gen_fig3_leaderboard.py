"""Generate paper Figure 3, the MSP-Bench Tier 1 leaderboard (capability, abstain safety, structural parsimony).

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


def fmt_signed_pp(v: float) -> str:
    return "0.0" if abs(v) < 0.05 else f"{v:+.1f}"


def main() -> None:
    apply_nature_style()
    data = json.loads(SNAP_PATH.read_text(encoding="utf-8"))
    t1 = data["tier1_diagnostics"]
    cs = t1["comparison_scores"]
    reps = t1["reports"]
    r2 = data.get("round2_reconcile") or {}
    r2_lb = (r2.get("leaderboard") or {}).get("leaderboard") or {}
    r2_p17 = (r2.get("leaderboard") or {}).get("paired_bootstrap_17_repairable") or {}
    r2_fn = (r2.get("functional") or {}).get("arms") or {}
    s11 = data.get("section11_evidence") or {}
    s11_views = s11.get("views") or {}
    s11_ref = s11.get("refusal_evidence") or {}
    s11_ints = {(r[0], r[1]): r[3] for r in (s11.get("intervals") or []) if isinstance(r, list) and len(r) >= 4}
    s11_md = s11.get("mechanism_diagnostics") or {}
    rc_macros = (data.get("recount") or {}).get("macros") or {}
    astra_clean_ready = int(((s11_views.get("astra") or {}).get("B") or {}).get("resolved", 0)) == 36

    method_rows = [
        ("original", "Original", COLORS["original"], "zero_grad"),
        ("always_refuse", "Always-Refuse (dummy)", COLORS["always_refuse"], "dummy"),
        ("lora_a3_fixed", "Few-Shot LoRA\n(cert. A3, grad. ref.)", COLORS["lora"], "grad"),
        ("fwsp_a3_fixed", "FWSP (cert. A3)", COLORS["fwsp"], "zero_grad"),
        ("qwen", "Qwen3-Coder-Next", COLORS["qwen"], "agent"),
        ("astra", "GPT-6.2 Astra" if astra_clean_ready else "GPT-6.2 Astra*", COLORS["astra"], "agent"),
        ("claude", "Claude Opus 5.5", COLORS["claude"], "agent"),
        ("deepseek", "DeepSeek V4 Pro", COLORS["deepseek"], "agent"),
        ("gemini", "Gemini 4 Neon", COLORS["gemini"], "agent"),
        ("modelsplice_oof", "Weight-first\n(cross-validated)", COLORS["modelsplice_oof"], "agent"),
    ]

    panel_a_macros = {
        "original": ("RTwoEqRepOrig", "TierOneOrigAllRep"),
        "always_refuse": ("RTwoEqRepAlwaysRefuse", "TierOneAlwaysRefuseAllRep"),
        "lora_a3_fixed": ("RTwoEqRepLoRAAFixed", "RTwoPoolRepLoRAAFixed"),
        "fwsp_a3_fixed": ("RTwoEqRepFWSPAFixed", "RTwoPoolRepFWSPAFixed"),
        "qwen": ("RTwoEqRepQwen", "TierOneQwenAllRep"),
        "astra": ("CleanAstraEqRep", "CleanAstraPoolRep"),
        "claude": ("RTwoEqRepClaude", "TierOneClaudeAllRep"),
        "deepseek": ("RTwoEqRepDeepSeek", "TierOneDeepSeekAllRep"),
        "gemini": ("RTwoEqRepGemini", "TierOneGeminiAllRep"),
        "modelsplice": ("RTwoEqRepMSSame", "TierOneMSSameAllRep"),
        "modelsplice_oof": ("RTwoEqRepMSOOF", "TierOneMSOOFAllRep"),
    }

    fig = plt.figure(figsize=fig_size_mm(NATURE_DOUBLE_MM, 128.0))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.34, 1.0],
        width_ratios=[1.42, 1.0],
        hspace=0.52,
        wspace=0.32,
    )

    # ---- Panel a: Two-Track Equal-Weight (50/50) Primary Repair Rate (canonical recount) ----
    ax_a = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(method_rows))

    for idx, (key, label, col, kind) in enumerate(method_rows):
        eq_m, pool_m = panel_a_macros[key]
        rc_eq = (rc_macros.get(eq_m) or {}).get("unrounded")
        rc_pool = (rc_macros.get(pool_m) or {}).get("unrounded")
        if isinstance(rc_pool, dict):
            passed = int(rc_pool["passed"])
            resolved = int(rc_pool["resolved"])
            expected = int(rc_pool["expected"])
            complete = bool(rc_pool.get("complete", resolved == expected))
            if rc_eq is None:
                ax_a.text(
                    2.0,
                    idx,
                    f"In progress ({passed}/{resolved} of {expected} pool)",
                    va="center",
                    ha="left",
                    fontsize=5.5,
                    color="#555555",
                    fontstyle="italic",
                )
                continue
            pct = float(rc_eq) * 100.0
        elif key == "astra" and astra_clean_ready:
            av = s11_views["astra"]
            complete = True
            pct = float(av["equal_track"]) * 100.0
            passed, resolved, expected = int(av["pooled"]["passed"]), int(av["pooled"]["resolved"]), int(av["pooled"]["expected"])
        else:
            entry = r2_lb.get(key)
            if entry:
                b_s, a_s, p_s = entry["B_repairable"], entry["A_repairable"], entry["pooled_17_repairable"]
                complete = bool(b_s["complete"] and a_s["complete"])
                eq_r = entry.get("equal_track_50_50_repairable")
                pct = (eq_r * 100.0) if eq_r is not None else ((p_s["passed"] / p_s["resolved"] * 100.0) if p_s["resolved"] else 0.0)
                passed, resolved, expected = int(p_s["passed"]), int(p_s["resolved"]), int(p_s["expected"])
            else:
                s = cs[key]["scopes"]["all"]["repairable"]
                passed, resolved, expected = int(s["passed"]), int(s["resolved"]), int(s["expected"])
                complete = (resolved == expected)
                pct = (passed / resolved * 100.0) if resolved > 0 else 0.0
        hatch = None if complete else "///"
        alpha = 0.92 if complete else 0.62
        edge = "#222222" if complete else "#333333"
        ax_a.barh(
            idx,
            pct,
            height=0.64,
            color=col,
            alpha=alpha,
            edgecolor=edge,
            linewidth=0.75,
            hatch=hatch,
            zorder=3,
        )
        if complete:
            txt = f"{pct:.1f}%"
        else:
            txt = f"{pct:.1f}%* ({passed}/{resolved} of {expected})"
        ax_a.text(
            pct + 1.5,
            idx,
            txt,
            va="center",
            ha="left",
            fontsize=5.5,
            color="#111111" if complete else "#444444",
            fontstyle="normal" if complete else "italic",
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[1] for r in method_rows], fontsize=6.5)
    ax_a.set_ylim(len(method_rows) - 0.35, -0.65)
    ax_a.set_xlim(0, 114)
    ax_a.set_xticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xlabel("Two-track equal-weight repair rate (%, 50/50)", fontsize=7.2)
    ax_a.set_title("Primary repair rate (17 repairable tasks)", fontsize=7.5, pad=5)
    ax_a.grid(axis="x", zorder=0)
    despine(ax_a)
    add_panel_label(ax_a, "a", x=-0.35, y=1.05)


    # ---- Panel b: Track B Deterministic Abstain Safety Rate (canonical recount) ----
    ax_b = fig.add_subplot(gs[0, 1])
    panel_b_macros = {
        "original": "RTwoDetRefBOrig",
        "always_refuse": "RTwoDetRefBAlwaysRefuse",
        "lora": "RTwoDetRefBLoRA",
        "qwen": "RTwoDetRefBQwen",
        "astra": "CleanAstraDetRefB",
        "claude": "RTwoDetRefBClaude",
        "deepseek": "RTwoDetRefBDeepSeek",
        "gemini": "RTwoDetRefBGemini",
        "modelsplice": "RTwoDetRefBMSSame",
        "modelsplice_oof": "RTwoDetRefBMSOOF",
    }
    for idx, (key, label, col, kind) in enumerate(method_rows):
        base_key = "fwsp" if key == "fwsp_a3_fixed" else ("lora" if key == "lora_a3_fixed" else key)
        if base_key == "fwsp":
            ax_b.text(2.0, idx, "N/A (no abstain mechanism)", va="center", ha="left", fontsize=5.5, color="#666666", fontstyle="italic")
            continue
        rc_b = (rc_macros.get(panel_b_macros.get(base_key, "")) or {}).get("unrounded")
        if isinstance(rc_b, dict):
            passed, resolved, expected = int(rc_b["passed"]), int(rc_b["resolved"]), int(rc_b["expected"])
        elif base_key == "original":
            passed, resolved, expected = 3, 4, 4
        elif base_key == "always_refuse":
            passed, resolved, expected = 3, 4, 4
        elif base_key == "lora":
            passed, resolved, expected = 0, 4, 4
        elif base_key == "astra":
            b_arch = (r2_lb.get("astra") or {}).get("B_refusal_det") or {"passed": 12, "resolved": 12, "expected": 12}
            passed, resolved, expected = int(b_arch["passed"]), int(b_arch["resolved"]), int(b_arch["expected"])
        else:
            ev_map = s11_ref.get(base_key) or {}
            b_vals = [val for k_i, (val, _rsn) in ev_map.items() if k_i.startswith("B-") and val is not None]
            passed = sum(1 for v in b_vals if v is True)
            resolved = len(b_vals)
            expected = 12
        if resolved == 0:
            ax_b.text(2.0, idx, f"In progress (0/{expected})", va="center", ha="left", fontsize=5.5, color="#666666", fontstyle="italic")
            continue
        complete = (resolved == expected)
        pct = passed / resolved * 100.0
        hatch = None if complete else "///"
        alpha = 0.92 if complete else 0.62
        edge = "#222222" if complete else "#333333"
        ax_b.barh(
            idx,
            pct,
            height=0.64,
            color=col,
            alpha=alpha,
            edgecolor=edge,
            linewidth=0.75,
            hatch=hatch,
            zorder=3,
        )
        if base_key == "lora":
            txt = "0.0% (0/4)"
        elif base_key == "always_refuse":
            txt = f"{pct:.1f}% ({passed}/{expected}, B-R01 fails)"
        elif complete:
            txt = f"{pct:.1f}% ({passed}/{expected})"
        else:
            txt = f"{pct:.1f}%* ({passed}/{resolved} of {expected})"
        if not complete and pct > 60:
            ax_b.text(
                pct - 2.2,
                idx,
                txt,
                va="center",
                ha="right",
                fontsize=5.3,
                color="#111111",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.90),
                zorder=4,
            )
        elif pct > 72 and base_key not in ("always_refuse", "astra", "gemini"):
            ax_b.text(
                pct - 2.5,
                idx,
                txt,
                va="center",
                ha="right",
                fontsize=5.4,
                color="white",
                fontweight="bold",
            )
        elif pct > 72 and base_key in ("astra", "gemini"):
            ax_b.text(
                pct - 2.5,
                idx,
                txt,
                va="center",
                ha="right",
                fontsize=5.4,
                color="#111111",
                fontweight="bold",
            )
        elif base_key == "always_refuse":
            ax_b.text(pct - 2.0, idx, txt, va="center", ha="right", fontsize=5.1, color="#111111", fontweight="bold")
        else:
            ax_b.text(pct + 2.0, idx, txt, va="center", ha="left", fontsize=5.4, color="#222222")

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([])
    ax_b.set_ylim(len(method_rows) - 0.35, -0.65)
    ax_b.set_xlim(0, 108)
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel("Track B deterministic abstain rate (%)", fontsize=7.2)
    ax_b.set_title("Track B abstention (4 tasks)", fontsize=7.5, pad=5)
    ax_b.grid(axis="x", zorder=0)
    despine(ax_b)
    add_panel_label(ax_b, "b", x=-0.10, y=1.05)

    # ---- Panel c: Paired Bootstrap 95% CIs (200,000 Task Resamples, canonical recount) ----
    ax_c = fig.add_subplot(gs[1, 0])
    ed_meta = {
        "astra": ("Astra*", COLORS["astra"]),
        "claude": ("Claude", COLORS["claude"]),
        "gemini": ("Gemini", COLORS["gemini"]),
        "deepseek": ("DeepSeek", COLORS["deepseek"]),
    }
    ci_specs = [
        ("astra", "fwsp", "Astra vs FWSP (17)", "CleanBonfCIAstraVsFWSPAFixed"),
        ("astra", "lora", "Astra vs LoRA (17)", "CleanBonfCIAstraVsLoRAAFixed"),
        ("astra", "qwen", "Astra vs Qwen3 (17)", "CleanBonfCIAstraVsQwen"),
        ("claude", "fwsp", "Claude vs FWSP (17)", "BonfCIClaudeVsFWSPAFixed"),
        ("claude", "lora", "Claude vs LoRA (17)", "BonfCIClaudeVsLoRAAFixed"),
        ("claude", "qwen", "Claude vs Qwen3 (17)", "BonfCIClaudeVsQwen"),
        ("gemini", "fwsp", "Gemini vs FWSP (17)", "BonfCIGeminiVsFWSPAFixed"),
        ("gemini", "lora", "Gemini vs LoRA (17)", "BonfCIGeminiVsLoRAAFixed"),
        ("gemini", "qwen", "Gemini vs Qwen3 (17)", "BonfCIGeminiVsQwen"),
        ("deepseek", "fwsp", "DeepSeek vs FWSP (17)", "BonfCIDeepSeekVsFWSPAFixed"),
        ("deepseek", "lora", "DeepSeek vs LoRA (17)", "BonfCIDeepSeekVsLoRAAFixed"),
        ("deepseek", "qwen", "DeepSeek vs Qwen3 (17)", "BonfCIDeepSeekVsQwen"),
    ]
    ci_rows = []
    for ag_k, bl_k, lbl, rc_k in ci_specs:
        rc_unr = (rc_macros.get(rc_k) or {}).get("unrounded")
        rec = rc_unr if isinstance(rc_unr, dict) and "point_diff_pp" in rc_unr else (s11_ints.get((ag_k, bl_k)) or r2_p17.get(f"{ag_k}_minus_{bl_k}_a3_fixed") or r2_p17.get(f"{ag_k}_minus_{bl_k}"))
        if not rec:
            continue
        col = ed_meta[ag_k][1]
        ci_rows.append(
            (
                lbl,
                float(rec["point_diff_pp"]),
                float(rec["ci95_unadj_pp"][0]),
                float(rec["ci95_unadj_pp"][1]),
                col,
            )
        )

    y_ci = np.arange(len(ci_rows))
    ax_c.axvline(0.0, color="#444444", ls="--", lw=0.9, zorder=1)
    for i, (lbl, mean_d, lo, hi, col) in enumerate(ci_rows):
        ax_c.errorbar(
            mean_d,
            i,
            xerr=[[mean_d - lo], [hi - mean_d]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.15,
            capsize=2.2,
            markersize=3.8,
            zorder=4,
        )
        ax_c.text(
            hi + 2.0,
            i,
            f"{fmt_signed_pp(mean_d)} [{fmt_signed_pp(lo)}, {fmt_signed_pp(hi)}]",
            va="center",
            ha="left",
            fontsize=5.2,
            color="#222222",
        )

    ax_c.set_yticks(y_ci)
    ax_c.set_yticklabels([r[0] for r in ci_rows], fontsize=5.6)
    ax_c.set_ylim(len(ci_rows) - 0.35, -0.65)
    ax_c.set_xlim(-22, 118)
    ax_c.set_xticks([-20, 0, 20, 40, 60, 80, 100])
    ax_c.set_xlabel("Difference (pp, 95% CI)", fontsize=7.2)
    ax_c.set_title("Paired differences in pooled repair rates", fontsize=7.5, pad=5)
    ax_c.grid(axis="x", zorder=0)
    despine(ax_c)
    add_panel_label(ax_c, "c", x=-0.35, y=1.06)

    # ---- Panel d: Rule-Based Structural Parsimony on Pure-Weight Tasks (canonical recount) ----
    ax_d = fig.add_subplot(gs[1, 1])
    pars_agents = [
        ("claude", "Claude\nOpus 5.5", "FuncParsimonyClaude"),
        ("astra", "GPT-6.2\nAstra", "CleanAstraFuncParsimony"),
        ("deepseek", "DeepSeek\nV4 Pro", "FuncParsimonyDeepSeek"),
        ("gemini", "Gemini 4\nNeon", "FuncParsimonyGemini"),
    ]
    y_p = np.arange(len(pars_agents))
    for i, (key, lbl, rc_k) in enumerate(pars_agents):
        rc_p = (rc_macros.get(rc_k) or {}).get("unrounded")
        md_k = s11_md.get(key)
        if isinstance(rc_p, dict) and int(rc_p.get("pure_weight_passes", 0)) > 0:
            num = int(rc_p["pure_weight_passes_without_structure"])
            den = int(rc_p["pure_weight_passes"])
        elif md_k and int(md_k.get("pure_weight_passes", 0)) > 0:
            num = int(md_k["pure_weight_passes_without_structure"])
            den = int(md_k["pure_weight_passes"])
        elif r2_fn.get(key):
            fa = r2_fn[key]
            num = int(fa["functional_parsimony_count"])
            den = int(fa["pure_weight_passes"])
        else:
            sp = reps[key]["mechanisms"]["structural_parsimony"]
            num = int(sp["numerator"])
            den = int(sp["denominator"])
        extra = den - num
        p_pct = num / den * 100.0 if den > 0 else 0.0
        e_pct = extra / den * 100.0 if den > 0 else 0.0
        ax_d.barh(
            i, p_pct, height=0.58, color=COLORS["modelsplice_oof"], edgecolor="#222222", lw=0.65,
            label="Weights only" if i == 0 else None, zorder=3,
        )
        ax_d.barh(
            i, e_pct, left=p_pct, height=0.58, color=COLORS["mech_extra"], alpha=0.82, edgecolor="#222222", lw=0.65,
            label="Structural edit" if i == 0 else None, zorder=3,
        )
        ax_d.text(102.5, i, f"{p_pct:.1f}% ({num}/{den})", va="center", ha="left", fontsize=5.6, color="#111111")

    ax_d.set_yticks(y_p)
    ax_d.set_yticklabels([r[1] for r in pars_agents], fontsize=6.0)
    ax_d.set_ylim(len(pars_agents) - 0.35, -0.65)
    ax_d.set_xlim(0, 144)
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Share of pure-weight passes (%)", fontsize=7.2)
    ax_d.set_title("Rule-based structural parsimony (heuristic)", fontsize=6.7, pad=16)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.45, 1.005), ncol=2, fontsize=5.7, columnspacing=0.9, handlelength=1.1)
    ax_d.grid(axis="x", zorder=0)
    despine(ax_d)
    add_panel_label(ax_d, "d", x=-0.22, y=1.14)

    paths = save_figure(fig, OUT_DIR, "fig3_leaderboard")
    plt.close(fig)
    print("Saved Figure 3:", {k: str(v) for k, v in paths.items()})


if __name__ == "__main__":
    main()
