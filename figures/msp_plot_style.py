"""Shared Nature-series plotting style and fixed colorblind-safe palette for the MSP paper figures.

Style conventions:
- Final journal print widths: 180 mm (double-column) / 88 mm (single-column)
- Sans-serif typography (Arial / Helvetica) with svg.fonttype = 'none' (editable SVG text)
- Printed font sizes: 7 pt ticks/body, <=8 pt axis labels, 8.5 pt bold lowercase panel labels
- Primary line widths 1.0-1.5 pt
- Fixed Okabe-Ito + Paul Tol colorblind-safe condition-to-color mapping across all figures
- Tri-format export: vector PDF, editable SVG, and 600 dpi PNG
"""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

MM_TO_IN = 1.0 / 25.4
NATURE_SINGLE_MM = 88.0
NATURE_DOUBLE_MM = 180.0

# Fixed condition-to-color mapping shared across every figure in the manuscript
# Okabe-Ito primary palette supplemented with Paul Tol muted hues (all CVD-safe)
COLORS = {
    "original": "#7A7A7A",              # Neutral medium gray
    "always_refuse": "#B8B8B8",         # Light neutral gray (analytical dummy)
    "fwsp": "#C49A00",                  # Dark Okabe-Ito gold/amber (readable on white)
    "weight_only": "#C49A00",           # Same hue for pure-weight closed-form
    "arch_only": "#999933",             # Tol olive (pure-architecture control)
    "lora": "#D55E00",                  # Okabe-Ito vermilion (gradient reference)
    "mask_rcnn": "#882255",             # Tol wine (gradient upper reference)
    "astra": "#E69F00",                 # Okabe-Ito orange (GPT-6.2 Astra)
    "claude": "#009E73",                # Okabe-Ito bluish green (Claude Opus 5.5)
    "gemini": "#CC79A7",                # Okabe-Ito reddish purple (Gemini 4 Neon)
    "deepseek": "#332288",              # Tol indigo (DeepSeek V4 Pro)
    "qwen": "#8C564B",                  # Warm brown (Qwen3-Coder-Next)
    "modelsplice_oof": "#0072B2",       # Okabe-Ito blue (weight-first ModelSplice, OOF-CV gate)
    "modelsplice_oof_claude": "#117733",# Deep forest green (weight-first ModelSplice OOF-CV, Claude arm)
    "modelsplice_samesample": "#56B4E9",# Okabe-Ito sky blue (same-sample ablation)
    "coord_only": "#44AA99",            # Tol teal (standalone coordinate ablation)
    # Mechanism semantics (for confusion / schematic panels)
    "mech_weight": "#C49A00",
    "mech_graph": "#56B4E9",
    "mech_joint": "#0072B2",
    "mech_refuse": "#009E73",
    "mech_extra": "#D55E00",
    "mech_unchanged": "#BDBDBD",
    "accept_zone": "#E6F4EA",
    "reject_zone": "#FCE8E6",
    "threshold": "#333333",
}


def apply_nature_style() -> None:
    """Apply Nature Machine Intelligence / Nature Computational Science rcParams."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.titlesize": 7.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.5,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#111111",
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "legend.handlelength": 1.4,
            "legend.handletextpad": 0.45,
            "legend.columnspacing": 1.0,
            "lines.linewidth": 1.25,
            "lines.markersize": 4.5,
            "patch.linewidth": 0.7,
            "grid.linewidth": 0.5,
            "grid.color": "#E0E0E0",
            "grid.linestyle": "-",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def fig_size_mm(width_mm: float, height_mm: float) -> tuple[float, float]:
    """Convert final print dimensions in millimetres to inches."""
    return (width_mm * MM_TO_IN, height_mm * MM_TO_IN)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.08) -> None:
    """Place a Nature-spec lowercase bold 8.5 pt panel label (a, b, c, ...)."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def despine(ax: plt.Axes, top: bool = True, right: bool = True) -> None:
    """Remove top and right axes spines cleanly."""
    if top:
        ax.spines["top"].set_visible(False)
    if right:
        ax.spines["right"].set_visible(False)


def save_figure(fig: plt.Figure, out_dir: Path | str, stem: str, png_dpi: int = 600) -> dict[str, Path]:
    """Export figure simultaneously to vector PDF, editable SVG, and 600 dpi PNG."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "pdf": out / f"{stem}.pdf",
        "svg": out / f"{stem}.svg",
        "png": out / f"{stem}.png",
    }
    fig.savefig(paths["pdf"], format="pdf")
    fig.savefig(paths["svg"], format="svg")
    fig.savefig(paths["png"], format="png", dpi=png_dpi)
    return paths
