<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="banner-dark.svg">
    <img alt="MSP，基礎模型的零梯度修復" src="banner.svg" width="100%">
  </picture>
</p>

<p align="center"><a href="../README.md">English</a> · <a href="README_zh.md">简体中文</a> · <b>繁體中文</b> · <a href="README_ja.md">日本語</a> · <a href="README_ko.md">한국어</a> · <a href="README_th.md">ภาษาไทย</a> · <a href="README_tr.md">Türkçe</a></p>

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

**Model-Space Programming（MSP）** 讓智慧代理在不計算模型參數梯度的情況下修復預訓練模型。修補程式可以只改權重、只改架構，或同時修改兩者。當輸入缺乏足夠證據時，模型也可以拒答。

**MSP-Bench** 包含 23 項任務。Track B 的 16 項任務在受控條件下建構故障，Track A 的 7 項任務取自公開模型本身的限制。評測時，系統先在網路隔離環境中只用校準資料從原始碼重新產生修補程式，再將其套用至原始模型，使用保留資料評分。

## 🔥 最新消息

- **2026-12** 預印本上線 [arXiv（2612.20369）](https://arxiv.org/abs/2612.20369)，同步公開 MSP-Bench v1 資料、實驗程式碼與專案網站。

## 實驗結果

下表摘自論文表 1。每個代理在每項任務上執行三次。修復分數取兩條軌道修復通過率的算術平均值，拒答另計。

| 代理 | Track B 修復 | Track A 修復 | 兩軌等權 | 合併統計 | 架構與聯合修復 | Track B 拒答 |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Astra‡ | 88.9% (32/36) | 53.3% (8/15) | 71.1% | 78.4% (40/51) | 84.8% (28/33) | 100.0% (12/12) |
| Claude Opus 5.5 | 69.4% (25/36) | 26.7% (4/15) | 48.1% | 56.9% (29/51) | 72.7% (24/33) | 100.0% (12/12) |
| Gemini 4 Neon | 77.8% (28/36) | 40.0% (6/15) | 58.9% | 66.7% (34/51) | 75.8% (25/33) | 100.0% (12/12) |
| DeepSeek V4 Pro | 75.0% (27/36) | 20.0% (3/15) | 47.5% | 58.8% (30/51) | 63.6% (21/33) | 91.7% (11/12) |
| Qwen3-Coder-Next | 13.9% (5/36) | 0.0% (0/15) | 6.9% | 9.8% (5/51) | 15.2% (5/33) | 66.7% (8/12) |

‡ 共用工具修正後重新執行。架構與聯合修復共 11 項任務，每個代理有 33 次嘗試。固定架構的 FWSP 和少樣本 LoRA 各執行一輪，均未通過這 11 項任務。LoRA 使用梯度，僅供比較。

## 快速上手

只需 Python 與 NumPy，即可從[每次執行的分數](../scores/per_run.csv)重算表 1 與配對 bootstrap 信賴區間。

```bash
git clone https://github.com/dengzhe-hou/Model-Space-Programming.git
cd Model-Space-Programming
python -m pip install numpy
python msp_bench/aggregate/recount_tier1.py
python msp_bench/aggregate/assemble_paper_receipt.py
```

本儲存庫保存了論文實驗所用的程式碼。完整的兩階段評測需要 Linux、GPU、Apptainer 1.5.3 或 bubblewrap，以及網路命名空間。部分指令碼仍依賴原實驗室的目錄結構，詳見 [STATUS.md](../STATUS.md)。

## 取得資料

從 Hugging Face 下載 Track B 的校準集與測試集、評分目標和每次執行的分數。

```bash
python -m pip install huggingface_hub
hf download dengzhe-hou/Model-Space-Programming --repo-type dataset --local-dir msp_bench_data
```

Track B 的測試答案現已公開，原資料切分不再適用於盲測。預訓練骨幹模型需依資料包中 `manifest.json` 指定的來源與版本另行取得。Track A 僅提供[資料準備指令碼](../tasks/track_a)，原始資料請從各自的來源取得。

## 社群參與

[貢獻指南與成績提交](../CONTRIBUTING.md) · [任務範本](../community/task_template/) · [回報錯誤](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=correction.yml) · [建議新方法](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=method.yml) · [提議新任務](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=task.yml) · [社群成績](https://dengzhe-hou.github.io/Model-Space-Programming/#community)

## 授權

程式碼採用 [MIT](../LICENSE)，MSP-Bench 資料採用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[第三方內容](../THIRD_PARTY.md)保留原授權條款。

[完整英文說明、圖表重現與引用](../README.md) · [回報問題](https://github.com/dengzhe-hou/Model-Space-Programming/issues)
