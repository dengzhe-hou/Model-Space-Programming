<h1 align="center">Model-Space Programming</h1>

<p align="center">
  <b>Official code for the paper "MSP: From Weight-Space Programming to Model-Space Programming for Zero-Gradient Repair of Foundation Models" and the <i>MSP-Bench</i> benchmark</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b?logo=arxiv&logoColor=white" alt="arXiv coming soon">
  <a href="https://dengzhe-hou.github.io/Model-Space-Programming/"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Project-Page-0a7cff" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/dengzhe-hou/Model-Space-Programming"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-MSP--Bench-ffd21e" alt="Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-MIT-2ea44f" alt="Code License MIT"></a>
  <a href="https://huggingface.co/datasets/dengzhe-hou/Model-Space-Programming"><img src="https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey" alt="Data License CC BY 4.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white" alt="Python 3.11">
</p>

<p align="center">
  Dengzhe Hou<sup>1,2</sup>&nbsp;&nbsp;
  Kazunori D Yamada<sup>1,2</sup>
  <br>
  <sup>1</sup>Graduate School of Information Sciences, Tohoku University&nbsp;&nbsp;&nbsp;<sup>2</sup>Unprecedented-scale Data Analytics Center, Tohoku University
</p>

<p align="center">
  📄 Paper (coming soon) ·
  <a href="https://dengzhe-hou.github.io/Model-Space-Programming/">🌐 Project Page</a> ·
  <a href="https://huggingface.co/datasets/dengzhe-hou/Model-Space-Programming">🤗 MSP-Bench</a> ·
  <a href="https://github.com/dengzhe-hou/Model-Space-Programming/issues">🐛 Issues</a>
</p>

---

<p align="center">
  <img src="docs/assets/img/fig1-teaser.png" width="100%" alt="Model-Space Programming overview">
</p>

**Model-Space Programming (MSP)** is a zero-gradient repair paradigm for pretrained foundation models. It extends Weight-Space Programming so that a single patch can edit a model's weights, its architecture, or both, or abstain when the input lacks the evidence needed to answer. **MSP-Bench** tests such patches on 23 locked tasks under one two-stage cold check.

## 🔥 News

- **[2026-12]** Initial public release of the code, the MSP-Bench v1 data and the project page.

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Results](#-results)
- [Repository Layout](#-repository-layout)
- [Getting Started](#-getting-started)
- [MSP-Bench Data](#-msp-bench-data)
- [Reproducing the Paper Figures](#-reproducing-the-paper-figures)
- [Citation](#-citation)
- [License](#-license)
- [Contact](#-contact)

## 🧠 Overview

Foundation models often fail on domain invariants such as molecular chirality, and fine-tuning on scarce data risks forgetting. Some of these failures cannot be repaired by weight editing at all, because the model's input representation or output space rules out what the task needs. Uni-Mol describes molecular geometry through pairwise distances, which can be identical for two mirror-image molecules, and Cellpose-SAM assigns one instance label per pixel, so it cannot express overlapping cells.

MSP makes the architecture an editable target for zero-gradient repair. An editing agent or forward-only solver inspects the public model source and a compact calibration split, then submits a standalone `apply_patch.py`. MSP-Bench replays that source from the original checkpoint and scores it on sealed held-out data.

## ✨ Key Features

- **Four repair regimes.** Tasks cover pure-weight edits (W), pure-architecture edits (A), joint architecture and weight edits (J), and abstention when evidence is missing (R).
- **23 locked tasks.** Track B holds 16 controlled tasks, four per regime, on ResNet-50, CLIP ViT-B/16, ModernBERT-base and a small MLP. Track A holds 7 native failures of public checkpoints in remote sensing, speech, vision, vision-language retrieval, long-context language and audio-visual question answering.
- **Two-stage cold check.** Cold generation regenerates each patch from source on calibration data alone in a network-isolated sandbox. Cold evaluation applies the sealed patch to the original checkpoint and scores it on held-out test data.
- **Zero-gradient and diff records.** Both stages enforce zero parameter gradients and record every change to parameters, buffers and architecture.
- **Deterministic abstention.** Abstention is scored from per-query records, not from a language-model judge.

## 📊 Results

Fixed-architecture baselines solved none of the 11 architecture and joint tasks, while coding agents passed up to 28 of 33 runs on them. Values below are copied from Table 1 of the paper.

| Method | Track B (12) | Track A (5) | 50/50 Mean | Pooled (17) | Arch.+Joint (11) | Track B Abstain (4) |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0.0% (0/12) | 0.0% (0/5) | 0.0% | 0.0% (0/17) | 0.0% (0/11) | 75.0% (3/4) |
| Always-Refuse (dummy) | 0.0% (0/12) | 0.0% (0/5) | 0.0% | 0.0% (0/17) | 0.0% (0/11) | 75.0% (3/4) |
| FWSP (cert. A3) | 33.3% (4/12) | 20.0% (1/5) | 26.7% | 29.4% (5/17) | 0.0% (0/11) | N/A (no abstain) |
| GPT-6.2 Astra‡ | 88.9% (32/36) | 53.3% (8/15) | 71.1% | 78.4% (40/51) | 84.8% (28/33) | 100.0% (12/12) |
| Claude Opus 5.5 | 69.4% (25/36) | 26.7% (4/15) | 48.1% | 56.9% (29/51) | 72.7% (24/33) | 100.0% (12/12) |
| Gemini 4 Neon | 77.8% (28/36) | 40.0% (6/15) | 58.9% | 66.7% (34/51) | 75.8% (25/33) | 100.0% (12/12) |
| DeepSeek V4 Pro | 75.0% (27/36) | 20.0% (3/15) | 47.5% | 58.8% (30/51) | 63.6% (21/33) | 91.7% (11/12) |
| Qwen3-Coder-Next | 13.9% (5/36) | 0.0% (0/15) | 6.9% | 9.8% (5/51) | 15.2% (5/33) | 66.7% (8/12) |
| Weight-first (cross-validated) | 50.0% (18/36) | 13.3% (2/15) | 31.7% | 39.2% (20/51) | 27.3% (9/33) | 91.7% (11/12) |
| Few-Shot LoRA (cert. A3, grad. ref.) | 25.0% (3/12) | 20.0% (1/5) | 22.5% | 23.5% (4/17) | 0.0% (0/11) | 0.0% (0/4) |

The primary repair score is the equal-weight mean of Track B and Track A. Abstention uses 12 runs per agent on the four Track B abstention tasks, where the original model and the Always-Refuse dummy reach 75.0% unrepaired. Baselines ran once per task. Few-shot LoRA uses gradients and is listed as a gradient reference. The GPT-6.2 Astra row (marked ‡) comes from a clean rerun after a shared tool fix.

## 📁 Repository Layout

```text
msp_bench/
  check/                 two-stage cold check, sandboxes, zero-gradient and state checks
  scoring/               Track B scoring, acceptance replay, baseline policy, centered R²
  aggregate/             Table 1 recount and paper numbers from scores/per_run.csv
  config.example.yaml    paths, sandbox settings and editor budgets
tasks/
  track_b/               specs, thresholds, builders, adapters and cold configs (16 tasks)
  track_a/               task interfaces, preparation scripts, scorers and id lists (7 tasks)
reference_patches/       one reference apply_patch.py per Track B task
baselines/               FWSP, few-shot LoRA and Always-Refuse
controls/weight_first/   Weight-first gated control
figures/                 scripts and summary data for Figures 3 to 5
scores/                  per-run results and the numbers printed in the paper
third_party/             WeightBench subset and third-party notices
docs/                    project page
STATUS.md                what runs outside the original lab environment
```

## 🚀 Getting Started

This release archives the code that produced the paper results. The statistics behind Table 1 run anywhere with Python and NumPy.

```bash
git clone https://github.com/dengzhe-hou/Model-Space-Programming.git
cd Model-Space-Programming
pip install numpy
python msp_bench/aggregate/recount_tier1.py          # writes scores/tier1_recount.json
python msp_bench/aggregate/assemble_paper_receipt.py # writes scores/paper_numbers.json
```

`scores/per_run.csv` holds one row per run with its pass decision and gate results. The two scripts recompute every Table 1 cell, the paired bootstrap intervals and the other paper numbers derived from it.

Running the two-stage cold check itself needs Linux, a GPU, Apptainer 1.5.3 or bubblewrap, and network namespaces. Copy `msp_bench/config.example.yaml` to `msp_bench/config.yaml`, set the paths, and install `requirements.txt`. Most of this code still expects the original lab layout, and [STATUS.md](STATUS.md) lists what remains before it runs elsewhere. We plan to make it portable in later releases.

## 🤗 MSP-Bench Data

The Track B task data are on Hugging Face under CC BY 4.0. They include calibration and test inputs, the small task checkpoints and fault deltas, the scoring targets, and the per-run scores.

```bash
pip install huggingface_hub
hf download dengzhe-hou/Model-Space-Programming --repo-type dataset --local-dir msp_bench_data
```

For older installations that provide `huggingface-cli`, use the following equivalent command.

```bash
huggingface-cli download dengzhe-hou/Model-Space-Programming --repo-type dataset --local-dir msp_bench_data
```

The pretrained backbones (ResNet-50, CLIP ViT-B/16 and ModernBERT-base) are not redistributed. `manifest.json` in the dataset pins the source and revision of each one. Track A data are not hosted either, and the preparation scripts in `tasks/track_a` rebuild them from the original sources. The Track B test targets are public, so blind scoring on these splits is no longer possible.

## 🖼️ Reproducing the Paper Figures

The data figures of the paper can be redrawn from the summary values in `figures/data/synced_summary.json`.

```bash
pip install matplotlib numpy
python figures/gen_fig3_leaderboard.py   # Figure 3, repair and abstention results
python figures/gen_fig4_unimol.py        # Figure 4, Uni-Mol case study
python figures/gen_fig5_cellpose.py      # Figure 5, Cellpose-SAM case study
```

Outputs are written to `figures/out` as PDF, SVG and PNG. Figures 1 and 2 are diagrams and are not generated by code.

## 📖 Citation

```bibtex
@article{hou2026msp,
  title   = {MSP: From Weight-Space Programming to Model-Space Programming
             for Zero-Gradient Repair of Foundation Models},
  author  = {Hou, Dengzhe and Yamada, Kazunori D},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## 📜 License

The code in this repository is released under the [MIT License](LICENSE). The MSP-Bench data on Hugging Face are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party models, datasets and code keep their original licenses, which are listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## 📮 Contact

For questions, please open a [GitHub issue](https://github.com/dengzhe-hou/Model-Space-Programming/issues) or contact Dengzhe Hou at dengzhe.hou.a5@tohoku.ac.jp.
