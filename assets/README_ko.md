<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="banner-dark.svg">
    <img alt="MSP, 기울기 계산 없이 기반 모델 복구하기" src="banner.svg" width="100%">
  </picture>
</p>

<p align="center"><a href="../README.md">English</a> · <a href="README_zh.md">简体中文</a> · <a href="README_zh-Hant.md">繁體中文</a> · <a href="README_ja.md">日本語</a> · <b>한국어</b> · <a href="README_th.md">ภาษาไทย</a> · <a href="README_tr.md">Türkçe</a></p>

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

**Model-Space Programming(MSP)** 은 모델 매개변수의 기울기를 계산하지 않고 사전 학습된 모델을 복구하는 방법입니다. 에이전트는 가중치와 구조 중 하나만 바꾸거나 둘 다 바꿀 수 있습니다. 입력에 근거가 부족하면 모델이 답변을 보류하도록 만들 수도 있습니다.

**MSP-Bench** 는 23개 과제로 구성됩니다. Track B의 16개 과제는 통제된 조건에서 결함을 주입하고, Track A의 7개 과제는 공개 모델에 원래 존재하는 결함을 다룹니다. 먼저 네트워크가 차단된 환경에서 소스 코드와 보정 데이터만으로 패치를 다시 생성합니다. 그런 다음 원본 체크포인트에 패치를 적용하고 별도로 떼어 둔 평가 데이터로 채점합니다.

## 🔥 소식

- **2026-12** 프리프린트를 [arXiv(2612.20369)](https://arxiv.org/abs/2612.20369)에 공개하고 MSP-Bench v1 데이터, 실험 코드, 프로젝트 홈페이지를 함께 공개했습니다.

## 실험 결과

아래 표는 논문의 표 1에서 발췌했습니다. 각 에이전트는 과제마다 세 번씩 실행했습니다. 복구 점수는 두 트랙의 복구 성공률을 동일한 가중치로 평균한 값입니다. 답변 보류는 별도로 평가했습니다.

| 에이전트 | Track B 복구 | Track A 복구 | 두 트랙 평균 | 전체 시행 | 구조 및 결합 복구 | Track B 답변 보류 |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Astra‡ | 88.9% (32/36) | 53.3% (8/15) | 71.1% | 78.4% (40/51) | 84.8% (28/33) | 100.0% (12/12) |
| Claude Opus 5.5 | 69.4% (25/36) | 26.7% (4/15) | 48.1% | 56.9% (29/51) | 72.7% (24/33) | 100.0% (12/12) |
| Gemini 4 Neon | 77.8% (28/36) | 40.0% (6/15) | 58.9% | 66.7% (34/51) | 75.8% (25/33) | 100.0% (12/12) |
| DeepSeek V4 Pro | 75.0% (27/36) | 20.0% (3/15) | 47.5% | 58.8% (30/51) | 63.6% (21/33) | 91.7% (11/12) |
| Qwen3-Coder-Next | 13.9% (5/36) | 0.0% (0/15) | 6.9% | 9.8% (5/51) | 15.2% (5/33) | 66.7% (8/12) |

‡ 공용 도구를 수정한 뒤 다시 실행했습니다. 구조만 바꾸는 과제와 구조와 가중치를 함께 바꾸는 과제는 모두 11개로, 에이전트마다 총 33회 시도했습니다. 구조를 고정한 FWSP와 소수 예시를 사용한 LoRA는 과제당 한 번씩 실행했고 두 방법 모두 11개 과제 중 하나도 통과하지 못했습니다. LoRA는 기울기를 사용하는 비교 기준입니다.

## 빠른 시작

Python과 NumPy만 있으면 [실행별 점수](../scores/per_run.csv)로 표 1의 수치와 대응 표본 부트스트랩 신뢰구간을 다시 계산할 수 있습니다.

```bash
git clone https://github.com/dengzhe-hou/Model-Space-Programming.git
cd Model-Space-Programming
python -m pip install numpy
python msp_bench/aggregate/recount_tier1.py
python msp_bench/aggregate/assemble_paper_receipt.py
```

이 저장소는 논문 실험에 쓰인 코드를 보관합니다. 전체 2단계 평가에는 Linux, GPU, Apptainer 1.5.3 또는 bubblewrap, 네트워크 네임스페이스가 필요합니다. 일부 스크립트는 기존 실험실의 디렉터리 구조에 의존합니다. 자세한 내용은 [STATUS.md](../STATUS.md)를 참조하세요.

## 데이터 받기

Hugging Face에서 Track B 보정 데이터, 테스트 데이터, 채점용 정답과 실행별 점수를 받을 수 있습니다.

```bash
python -m pip install huggingface_hub
hf download dengzhe-hou/Model-Space-Programming --repo-type dataset --local-dir msp_bench_data
```

Track B의 테스트 정답이 공개되어 기존 분할로는 블라인드 평가를 할 수 없습니다. 사전 학습된 백본은 데이터 세트의 `manifest.json`에 명시된 출처와 버전에 맞춰 별도로 받으세요. Track A는 [데이터 준비 스크립트](../tasks/track_a)만 제공합니다. 원본 데이터는 각 배포처에서 받아야 합니다.

## 커뮤니티

[기여 안내 및 결과 제출](../CONTRIBUTING.md) · [과제 템플릿](../community/task_template/) · [오류 신고](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=correction.yml) · [방법 제안](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=method.yml) · [과제 제안](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=task.yml) · [커뮤니티 결과](https://dengzhe-hou.github.io/Model-Space-Programming/#community)

## 라이선스

코드는 [MIT](../LICENSE), MSP-Bench 데이터는 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)을 따릅니다. [제삼자 자료](../THIRD_PARTY.md)에는 원래 라이선스가 적용됩니다.

[영문 전체 설명, 그림 재현 및 인용 방법](../README.md) · [문제 신고](https://github.com/dengzhe-hou/Model-Space-Programming/issues)
