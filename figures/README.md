# Figure scripts

This folder holds the plotting code for the result figures of the paper "MSP: From Weight-Space Programming to Model-Space Programming for Zero-Gradient Repair of Foundation Models".

| Script | Paper figure |
| --- | --- |
| `gen_fig3_leaderboard.py` | Figure 3, the MSP-Bench Tier 1 leaderboard |
| `gen_fig4_unimol.py` | Figure 4, Uni-Mol chirality repair and ESOL retention |
| `gen_fig5_cellpose.py` | Figure 5, Cellpose-SAM on the LIVECell test split |

`msp_plot_style.py` holds the shared figure sizes, fonts and colour palette.

## Data

`data/synced_summary.json` holds the summary values drawn in the figures. The three scripts read only this file and need no model, dataset or GPU. Fields that pointed to lab file paths or recorded job details were removed from it before release. The numeric values were left unchanged.

## Running

The scripts need Python 3.9 or newer with numpy and matplotlib. They were last run with matplotlib 3.10.8 and numpy 2.4.4. Run them from any directory.

```
python figures/gen_fig3_leaderboard.py
python figures/gen_fig4_unimol.py
python figures/gen_fig5_cellpose.py
```

Each script writes a vector PDF, an editable SVG and a 600 dpi PNG to `figures/out`, which is created on the first run. The style asks for Arial and falls back to DejaVu Sans, so text widths can differ slightly on a machine without Arial. The paper versions were exported through a vector editor after a few value labels were moved by hand, so the redrawn figures show the same text and values with small differences in label position.
