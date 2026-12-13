# Third-party models, datasets and code

The code in this repository is released under the MIT License, and the MSP-Bench data on Hugging Face are released under CC BY 4.0. The pretrained models, datasets and code listed below belong to their authors and keep their own licenses and terms. Each license was read at the linked source on 2026-12-13, and anything we could not confirm is marked "Not verified".

Where a revision is given, it is the one pinned in `tasks/`. Where the released code does not pin an identifier, the table says so.

## Track B models

| Asset | Identifier or revision | Used for | License | Source link |
|---|---|---|---|---|
| torchvision ResNet-50 | `ResNet50_Weights.IMAGENET1K_V1`, file `resnet50-0676ba61.pth` | Track B backbone for B-W02, B-G02, B-J04 and B-R02 | The torchvision code is under the BSD 3-Clause License. The torchvision documentation says pretrained weights may carry their own licenses or terms derived from the training data, and that users must check whether they may use them. The ImageNet terms themselves are Not verified because the ImageNet site could not be reached. | [torchvision LICENSE](https://github.com/pytorch/vision/blob/main/LICENSE), [weights note](https://docs.pytorch.org/vision/stable/models.html), [ResNet-50 page](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) |
| CLIP ViT-B/16 | `openai/clip-vit-base-patch16` at `57c216476eefef5ab752ec549e440a49ae4ae5f3` | Track B backbone for B-W03, B-G04, B-J02 and B-R04. The A6 preparation scripts also read its config. | No license stated at the source (the Hugging Face model card). The card describes the model as a research output and says any deployed use is out of scope. The OpenAI CLIP code repository is under the MIT License. | [Hugging Face](https://huggingface.co/openai/clip-vit-base-patch16), [openai/CLIP LICENSE](https://github.com/openai/CLIP/blob/main/LICENSE) |
| ModernBERT-base | `answerdotai/ModernBERT-base` at `8949b909ec900327062f0ebf497f51aef5e6f0c8` | Track B backbone for B-W04, B-G03, B-J03 and B-R03 | Apache License 2.0 | [Hugging Face](https://huggingface.co/answerdotai/ModernBERT-base) |
| MNIST MLP | `dacorvo/mnist-mlp` at `7ed1e96d182395fd7380ea8495b9eb2364ce9dc1` | Task model for B-G01, B-J01 and B-R01. The weights are redistributed in the Hugging Face dataset. | Apache License 2.0. The architecture notice is in `third_party/NOTICE`. | [Hugging Face](https://huggingface.co/dacorvo/mnist-mlp) |

## Track B data

| Asset | Identifier or revision | Used for | License | Source link |
|---|---|---|---|---|
| MNIST | `ylecun/mnist` at `77f3279092a1c1579b2250db8eafed0ad422088c`, file `mnist/test-00000-of-00001.parquet` | Source images and source ids for every Track B task except B-W01 | MIT License, as stated on the Hugging Face dataset card | [Hugging Face](https://huggingface.co/datasets/ylecun/mnist) |
| WeightBench-derived probes | WeightBench commit `8b6c71790a189a5f3482e10f3c270d0d74dd2723` | Probes and synthetic material for B-W01 and B-R01. The WeightBench families used here are seeded synthetic networks and data. | MIT License. See `third_party/NOTICE` for the included files. | [GitHub](https://github.com/Aayush-Marasini/WeightBench) |

## Track A models

| Asset | Identifier or revision | Used for | License | Source link |
|---|---|---|---|---|
| RemoteCLIP ViT-B-32 | `chendelong/RemoteCLIP` at `bf1d8a3ccf2ddbf7c875705e46373bfe542bce38`, file `RemoteCLIP-ViT-B-32.pt` | A1 | No license stated at the source (the Hugging Face repository has no model card). The official RemoteCLIP GitHub repository is under the Apache License 2.0. | [Hugging Face](https://huggingface.co/chendelong/RemoteCLIP), [GitHub LICENSE](https://github.com/ChenDelong1999/RemoteCLIP/blob/main/LICENSE) |
| Distil-Whisper distil-small.en | `distil-whisper/distil-small.en` at `9e4a67ca4569c30be43a3fe7fba1621e504f0093` | A3 | MIT License | [Hugging Face](https://huggingface.co/distil-whisper/distil-small.en) |
| DINOv2 ViT-g/14 | The released code does not pin a Hugging Face id. `tasks/track_a/A4/task.py` requires the 40-layer, 1536-wide SwiGLU model with 257 native output tokens, which is the variant without registers. `facebook/dinov2-giant` has this configuration. | A4 | Apache License 2.0 for `facebook/dinov2-giant` and for the official DINOv2 repository | [Hugging Face](https://huggingface.co/facebook/dinov2-giant), [GitHub LICENSE](https://github.com/facebookresearch/dinov2/blob/main/LICENSE) |
| SatMAE++ ViT-L, fMoW-RGB release | The released code does not pin the checkpoint. The authors publish an fMoW-RGB pretrained checkpoint (`mubashir04/checkpoint_ViT-L_pretrain_fmow_rgb`) and a finetuned one (`mubashir04/checkpoint_ViT-L_finetune_fmow_rgb`). | A6 | Apache License 2.0 for both fMoW-RGB checkpoints and for the SatMAE++ code repository | [GitHub](https://github.com/techmn/satmae_pp), [pretrained](https://huggingface.co/mubashir04/checkpoint_ViT-L_pretrain_fmow_rgb), [finetuned](https://huggingface.co/mubashir04/checkpoint_ViT-L_finetune_fmow_rgb) |
| CLIP ViT-L/14 | The released code does not pin an identifier. It loads a Hugging Face `CLIPModel` snapshot with 77 text positions. The OpenAI release of this model is `openai/clip-vit-large-patch14`. | A7 | No license stated at the source (the Hugging Face model card for `openai/clip-vit-large-patch14`). The card describes the model as a research output and says any deployed use is out of scope. The OpenAI CLIP code repository is under the MIT License. | [Hugging Face](https://huggingface.co/openai/clip-vit-large-patch14), [openai/CLIP LICENSE](https://github.com/openai/CLIP/blob/main/LICENSE) |
| Qwen3.5-0.8B | `Qwen/Qwen3.5-0.8B`, as named in the paper. The code does not pin a revision. | A9 | Apache License 2.0 | [Hugging Face](https://huggingface.co/Qwen/Qwen3.5-0.8B), [LICENSE](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/LICENSE) |
| Qwen2.5-VL-7B-Instruct | `Qwen/Qwen2.5-VL-7B-Instruct` at `cc594898137f460bfe9f0759e9844b3ce807cfb5` | A10 | Apache License 2.0 | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |

## Track A data

| Asset | Identifier or revision | Used for | License | Source link |
|---|---|---|---|---|
| EuroSAT | `torchgeo/eurosat` at `1ce6f1bfb56db63fd91b6ecc466ea67f2509774c` (official test split list) and Zenodo record 7711810 (`EuroSAT_RGB.zip`, `EuroSAT_MS.zip`) | A1 and A6 | MIT License on the torchgeo dataset card, the Zenodo record and the EuroSAT GitHub repository. The EuroSAT README also asks users to consider the Copernicus Sentinel data terms. | [torchgeo/eurosat](https://huggingface.co/datasets/torchgeo/eurosat), [Zenodo](https://zenodo.org/records/7711810), [GitHub](https://github.com/phelber/EuroSAT) |
| RSICD | `caglarmert/RSICD-captions` at `34048ea9c8524edfa6557ee350486ce476a9832e` and the author archive `201528014227051/RSICD_optimal` at `fc33b4555e4baa4d2f05ff0449479c89da2eeac2` | A1 retrieval retention | No license stated at the source. We checked the Hugging Face dataset card and the author repository, which has no LICENSE file and no license statement in its README. The README says the images were collected from Google Earth, Baidu Map, MapABC and Tianditu. | [Hugging Face mirror](https://huggingface.co/datasets/caglarmert/RSICD-captions), [author repository](https://github.com/201528014227051/RSICD_optimal) |
| LibriSpeech | `openslr/librispeech_asr` at `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1` (`clean/test`). The development screen read the `clean` validation rows through the datasets server without a pinned revision. | A3 speech retention | CC BY 4.0 on the OpenSLR page and the Hugging Face dataset card | [OpenSLR](https://www.openslr.org/12), [Hugging Face](https://huggingface.co/datasets/openslr/librispeech_asr) |
| Whisper hallucination probes | `Scicom-intl/Whisper-Hallucination` at `8126be4a4b83afefeef9394ff1312b635a499d82`, config `nonspeech` | A3 non-speech clips | The dataset card lists CC BY 4.0, CC BY-SA 4.0, CC0 1.0, MIT and Apache 2.0 at the dataset level and does not assign one of them to the `nonspeech` subset. The card says these clips come from FSD50K. | [Hugging Face](https://huggingface.co/datasets/Scicom-intl/Whisper-Hallucination) |
| ADE20K | `ADEChallengeData2016` official validation images and annotations | A4 | Custom terms. Images may be used only for non-commercial research and educational purposes, and MIT CSAIL does not own their copyright. The annotations and software are under a BSD-3 license. | [ADE20K terms](https://ade20k.csail.mit.edu/terms) |
| DOCCI | Official test split (5,000 pairs) from `https://storage.googleapis.com/docci/data/` | A7 evaluation | CC BY 4.0 for the images and descriptions, as stated on the DOCCI page and the Hugging Face card | [DOCCI](https://google.github.io/docci/), [Hugging Face](https://huggingface.co/datasets/google/docci) |
| Urban1K | The released code does not pin an identifier. The Long-CLIP authors publish Urban1K as `BeichenZhang/Urban1k`. | A7 calibration (50 pairs) | CC BY-NC 4.0, as stated on the Hugging Face dataset card | [Hugging Face](https://huggingface.co/datasets/BeichenZhang/Urban1k), [Long-CLIP](https://github.com/beichenzbc/Long-CLIP) |
| COCO | The released code does not pin an identifier or split file. | A7 retention (128 images, 640 captions) | Custom terms. The annotations are under CC BY 4.0. The COCO Consortium does not own the images, and their use must follow the Flickr Terms of Use. | [COCO terms of use](https://cocodataset.org/#termsofuse) |
| LongBench v2 | `THUDM/LongBench-v2` at `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`. Hugging Face now serves this repository as `zai-org/LongBench-v2`. | A9 | Apache License 2.0, as stated on the Hugging Face dataset card. The LongBench answer parser is covered in `third_party/NOTICE`. | [Hugging Face](https://huggingface.co/datasets/zai-org/LongBench-v2) |
| MUSIC-AVQA | Official validation annotations and the video mirror `Night-Quiet/Music-avqa-video` at `2f6433c4ce4b1428997fe2cc4530920cec31860d` | A10 | The project page states that the datasets are under CC BY-NC 4.0. The GitHub LICENSE file is MIT, while the GitHub README names GPL v3. The video mirror states no license. | [Project page](https://gewu-lab.github.io/MUSIC-AVQA/), [GitHub](https://github.com/GeWu-Lab/MUSIC-AVQA), [video mirror](https://huggingface.co/datasets/Night-Quiet/Music-avqa-video) |

## Case-study assets

The Uni-Mol and Cellpose-SAM case-study pipelines are not included in this repository, so the identifiers below come from the paper and the official sources rather than from pinned code.

| Asset | Identifier or revision | Used for | License | Source link |
|---|---|---|---|---|
| Uni-Mol | Not pinned in this repository | Chirality case study | MIT License | [GitHub](https://github.com/deepmodeling/Uni-Mol), [LICENSE](https://github.com/deepmodeling/Uni-Mol/blob/main/LICENSE) |
| SSPBench | Zenodo record 21253431 (`SSPBench.zip`) | R/S chirality calibration, validation and sealed test molecules | CC BY 4.0, as stated on the Zenodo record | [Zenodo](https://zenodo.org/records/21253431), [CAMF repository](https://github.com/linshaolong11/CAMF) |
| ESOL | Not pinned in this repository | Solubility retention (86 held-out molecules) | Not verified. The original data accompany Delaney (2004) in J. Chem. Inf. Comput. Sci. The publisher page returned an access error, and Crossref lists no license for the article. | [Article DOI](https://doi.org/10.1021/ci034243x) |
| Cellpose-SAM | Weights from `mouseland/cellpose-sam`. The model file is not pinned in this repository. | Overlapping-cell case study | BSD 3-Clause for the Cellpose code and the Hugging Face weights. The Cellpose README states that all Cellpose models are trained on data licensed under CC BY-NC. | [GitHub](https://github.com/MouseLand/cellpose), [LICENSE](https://github.com/MouseLand/cellpose/blob/main/LICENSE), [Hugging Face](https://huggingface.co/mouseland/cellpose-sam) |
| LIVECell | Official test split | Overlapping-cell evaluation, calibration and validation | Images, annotations and models are under CC BY-NC 4.0. The software source code is under the MIT License. | [GitHub](https://github.com/sartorius-research/LIVECell) |

## Redistribution

MSP-Bench does not redistribute the pretrained backbones or the Track A data. Users fetch them from the sources above and use them under those sources' terms. The MSP-Bench dataset on Hugging Face contains tensors derived from MNIST and probes derived from the synthetic WeightBench families. Code included from other projects is described in `third_party/NOTICE`.
