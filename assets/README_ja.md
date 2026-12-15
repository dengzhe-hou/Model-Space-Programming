<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="banner-dark.svg">
    <img alt="MSP、勾配を使わずに基盤モデルを修復" src="banner.svg" width="100%">
  </picture>
</p>

<p align="center"><a href="../README.md">English</a> · <a href="README_zh.md">简体中文</a> · <a href="README_zh-Hant.md">繁體中文</a> · <b>日本語</b> · <a href="README_ko.md">한국어</a> · <a href="README_th.md">ภาษาไทย</a> · <a href="README_tr.md">Türkçe</a></p>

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

**Model-Space Programming（MSP）** は、モデルのパラメータ勾配を計算せずに、事前学習済みモデルを修復する手法です。エージェントは重みだけ、アーキテクチャだけ、あるいは両方を変更できます。入力に十分な根拠がないときは、モデルが回答を控えるようにすることもできます。

**MSP-Bench** は 23 のタスクで構成されます。Track B の 16 タスクでは制御された条件で不具合を導入し、Track A の 7 タスクでは公開モデルにもともとある不具合を扱います。まず、ネットワークから隔離した環境で、ソースコードと校正用データだけを使ってパッチを再生成します。次に、元のチェックポイントにパッチを適用し、評価用に取り分けたデータで採点します。

## 🔥 お知らせ

- **2026-12** プレプリントを [arXiv（2612.20369）](https://arxiv.org/abs/2612.20369) で公開し、MSP-Bench v1 のデータ、実験コード、プロジェクトサイトも公開しました。

## 実験結果

以下は論文の表 1 の抜粋です。各エージェントは各タスクを 3 回ずつ実行しました。修復スコアは両トラックの修復成功率の単純平均です。回答を控える能力は別に評価しました。

| エージェント | Track B 修復 | Track A 修復 | 両トラックの平均 | 全試行の合計 | 構造変更と同時修復 | Track B 回答保留 |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Astra‡ | 88.9% (32/36) | 53.3% (8/15) | 71.1% | 78.4% (40/51) | 84.8% (28/33) | 100.0% (12/12) |
| Claude Opus 5.5 | 69.4% (25/36) | 26.7% (4/15) | 48.1% | 56.9% (29/51) | 72.7% (24/33) | 100.0% (12/12) |
| Gemini 4 Neon | 77.8% (28/36) | 40.0% (6/15) | 58.9% | 66.7% (34/51) | 75.8% (25/33) | 100.0% (12/12) |
| DeepSeek V4 Pro | 75.0% (27/36) | 20.0% (3/15) | 47.5% | 58.8% (30/51) | 63.6% (21/33) | 91.7% (11/12) |
| Qwen3-Coder-Next | 13.9% (5/36) | 0.0% (0/15) | 6.9% | 9.8% (5/51) | 15.2% (5/33) | 66.7% (8/12) |

‡ 共通ツールの修正後に再実行しました。構造のみを変更するタスクと、構造と重みの両方を変更するタスクは計 11 件で、各エージェントが計 33 回試行しました。構造を固定した FWSP と少数例の LoRA は各タスクを 1 回ずつ実行し、どちらも 11 件すべてで合格条件を満たしませんでした。LoRA は勾配を使う比較対象です。

## クイックスタート

Python と NumPy だけで、[試行ごとのスコア](../scores/per_run.csv)から表 1 の値と対応のあるブートストラップ信頼区間を再計算できます。

```bash
git clone https://github.com/dengzhe-hou/Model-Space-Programming.git
cd Model-Space-Programming
python -m pip install numpy
python msp_bench/aggregate/recount_tier1.py
python msp_bench/aggregate/assemble_paper_receipt.py
```

このリポジトリは論文で使用した実験コードを保存したものです。2 段階の評価には Linux、GPU、Apptainer 1.5.3 または bubblewrap、ネットワーク名前空間が必要です。一部のスクリプトは元の実験環境のディレクトリ構成に依存します。詳しくは [STATUS.md](../STATUS.md) を参照してください。

## データの取得

Hugging Face から Track B の校正用データ、テストデータ、採点用の正解データ、試行ごとのスコアを取得できます。

```bash
python -m pip install huggingface_hub
hf download dengzhe-hou/Model-Space-Programming --repo-type dataset --local-dir msp_bench_data
```

Track B の正解は公開済みのため、同じ分割ではブラインド評価ができません。事前学習済みのバックボーンは、データセット内の `manifest.json` に記載の入手先とバージョンを確認して別途取得してください。Track A は[データ準備用のスクリプト](../tasks/track_a)のみを提供します。元データは各配布元から取得してください。

## コミュニティ

[貢献ガイドと結果の提出](../CONTRIBUTING.md) · [タスクのひな形](../community/task_template/) · [誤りを報告](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=correction.yml) · [手法を提案](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=method.yml) · [タスクを提案](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=task.yml) · [コミュニティの結果](https://dengzhe-hou.github.io/Model-Space-Programming/#community)

## ライセンス

コードには [MIT](../LICENSE)、MSP-Bench のデータには [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) を適用します。[第三者の著作物](../THIRD_PARTY.md)には元のライセンスが適用されます。

[英語版の全文、図の再現手順、引用方法](../README.md) · [問題を報告する](https://github.com/dengzhe-hou/Model-Space-Programming/issues)
