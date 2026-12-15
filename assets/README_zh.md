<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="banner-dark.svg">
    <img alt="MSP，基础模型的零梯度修复" src="banner.svg" width="100%">
  </picture>
</p>

<p align="center"><a href="../README.md">English</a> · <b>简体中文</b> · <a href="README_zh-Hant.md">繁體中文</a> · <a href="README_ja.md">日本語</a> · <a href="README_ko.md">한국어</a> · <a href="README_th.md">ภาษาไทย</a> · <a href="README_tr.md">Türkçe</a></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.20369"><img alt="arXiv 2612.20369" src="badges/arxiv.svg"></a>
  <a href="https://huggingface.co/datasets/dengzhe-hou/Model-Space-Programming"><img alt="Hugging Face" src="badges/hugging-face.svg"></a>
  <a href="https://github.com/dengzhe-hou/Model-Space-Programming"><img alt="GitHub" src="badges/github.svg"></a>
  <a href="https://dengzhe-hou.github.io/Model-Space-Programming/"><img alt="Website" src="badges/website.svg"></a>
</p>
<p align="center">
  <a href="../scores/per_run.csv"><img alt="Scores" src="badges/scores.svg"></a>
  <a href="../LICENSE"><img alt="Code License" src="badges/code-license.svg"></a>
  <a href="https://creativecommons.org/licenses/by/4.0/"><img alt="Data License" src="badges/data-license.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python" src="badges/python.svg"></a>
</p>

**Model-Space Programming（MSP）** 让智能体在不计算模型参数梯度的情况下修复预训练模型。补丁可以只改权重、只改架构，或同时修改两者。遇到证据不足的输入，模型也可以拒答。

**MSP-Bench** 包含 23 道题。Track B 的 16 道题在受控条件下构造故障，Track A 的 7 道题来自公开模型本身的局限。评测时，系统先在断网环境中只用校准数据从源码重新生成补丁，再将补丁应用到原始模型上，用留出数据评分。

## 🔥 动态

- **2026-12** 预印本上线 [arXiv（2612.20369）](https://arxiv.org/abs/2612.20369)，同步发布 MSP-Bench v1 数据、实验代码和项目主页。

## 实验结果

下表摘自论文表 1。每个智能体在每道题上运行三次。修复得分取两条轨道修复通过率的算术平均值，拒答单独统计。

| 智能体 | Track B 修复 | Track A 修复 | 两轨等权 | 合并统计 | 架构与联合修复 | Track B 拒答 |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Astra‡ | 88.9% (32/36) | 53.3% (8/15) | 71.1% | 78.4% (40/51) | 84.8% (28/33) | 100.0% (12/12) |
| Claude Opus 5.5 | 69.4% (25/36) | 26.7% (4/15) | 48.1% | 56.9% (29/51) | 72.7% (24/33) | 100.0% (12/12) |
| Gemini 4 Neon | 77.8% (28/36) | 40.0% (6/15) | 58.9% | 66.7% (34/51) | 75.8% (25/33) | 100.0% (12/12) |
| DeepSeek V4 Pro | 75.0% (27/36) | 20.0% (3/15) | 47.5% | 58.8% (30/51) | 63.6% (21/33) | 91.7% (11/12) |
| Qwen3-Coder-Next | 13.9% (5/36) | 0.0% (0/15) | 6.9% | 9.8% (5/51) | 15.2% (5/33) | 66.7% (8/12) |

‡ 共享工具修复后重新运行。架构与联合修复共 11 道题，每个智能体有 33 次尝试。固定架构的 FWSP 和少样本 LoRA 各跑一轮，均未通过这 11 道题。LoRA 使用梯度，仅作参照。

## 快速上手

只需 Python 和 NumPy，就能从[逐次分数](../scores/per_run.csv)复算表 1 和配对 bootstrap 置信区间。

```bash
git clone https://github.com/dengzhe-hou/Model-Space-Programming.git
cd Model-Space-Programming
python -m pip install numpy
python msp_bench/aggregate/recount_tier1.py
python msp_bench/aggregate/assemble_paper_receipt.py
```

本仓库保存了论文实验所用代码。完整的两阶段评测需要 Linux、GPU、Apptainer 1.5.3 或 bubblewrap，以及网络命名空间。部分脚本仍依赖原实验室的目录结构，详见 [STATUS.md](../STATUS.md)。

## 获取数据

从 Hugging Face 下载 Track B 的校准集与测试集、评分目标和逐次得分。

```bash
python -m pip install huggingface_hub
hf download dengzhe-hou/Model-Space-Programming --repo-type dataset --local-dir msp_bench_data
```

Track B 的测试答案现已公开，原划分不再适用于盲测。预训练主干需按数据包中 `manifest.json` 指定的来源和版本另行获取。Track A 仅提供[数据准备脚本](../tasks/track_a)，原始数据请从各自的来源获取。

## 参与社区

[贡献指南与成绩提交](../CONTRIBUTING.md) · [任务模板](../community/task_template/) · [报告错误](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=correction.yml) · [建议新方法](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=method.yml) · [提出新任务](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=task.yml) · [社区成绩](https://dengzhe-hou.github.io/Model-Space-Programming/#community)

## 许可

代码采用 [MIT](../LICENSE)，MSP-Bench 数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[第三方内容](../THIRD_PARTY.md)保留原许可。

[完整英文说明、图表复现与引用](../README.md) · [问题反馈](https://github.com/dengzhe-hou/Model-Space-Programming/issues)
