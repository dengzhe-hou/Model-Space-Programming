<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="banner-dark.svg">
    <img alt="MSP การซ่อมโมเดลพื้นฐานโดยไม่ใช้เกรเดียนต์" src="banner.svg" width="100%">
  </picture>
</p>

<p align="center"><a href="../README.md">English</a> · <a href="README_zh.md">简体中文</a> · <a href="README_zh-Hant.md">繁體中文</a> · <a href="README_ja.md">日本語</a> · <a href="README_ko.md">한국어</a> · <b>ภาษาไทย</b> · <a href="README_tr.md">Türkçe</a></p>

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

**Model-Space Programming (MSP)** เป็นวิธีซ่อมโมเดลที่ผ่านการฝึกมาแล้วโดยไม่ต้องคำนวณเกรเดียนต์ของพารามิเตอร์ เอเจนต์เลือกแก้เฉพาะน้ำหนัก เฉพาะสถาปัตยกรรม หรือทั้งสองอย่างได้ และยังปรับให้โมเดลงดตอบเมื่อข้อมูลที่ได้รับมีหลักฐานไม่เพียงพอได้ด้วย

**MSP-Bench** ประกอบด้วย 23 โจทย์ โดย Track B มี 16 โจทย์ที่จงใจสร้างข้อบกพร่องภายใต้เงื่อนไขที่ควบคุม ส่วน Track A มี 7 โจทย์ที่ทดสอบข้อบกพร่องเดิมของโมเดลสาธารณะ ขั้นแรก ระบบสร้างแพตช์ขึ้นใหม่ในสภาพแวดล้อมที่ตัดการเชื่อมต่อเครือข่าย โดยใช้เพียงซอร์สโค้ดและข้อมูลสำหรับปรับเทียบ จากนั้นจึงนำแพตช์ไปใช้กับเช็กพอยต์ต้นฉบับและให้คะแนนด้วยข้อมูลที่กันไว้สำหรับประเมิน

## 🔥 ข่าวสาร

- **2026-12** เผยแพร่ข้อมูล MSP-Bench v1 โค้ดการทดลอง และเว็บไซต์โครงการ ([arXiv:2612.20369](https://arxiv.org/abs/2612.20369))

## ผลการทดลอง

ตารางนี้คัดมาจากตารางที่ 1 ในบทความ เอเจนต์แต่ละตัวทำโจทย์ละ 3 ครั้ง คะแนนการซ่อมคือค่าเฉลี่ยของอัตราความสำเร็จในการซ่อมของทั้งสองแทร็ก โดยให้น้ำหนักเท่ากัน ส่วนการงดตอบมีการประเมินแยกต่างหาก

| เอเจนต์ | การซ่อม Track B | การซ่อม Track A | ค่าเฉลี่ยสองแทร็ก | รวมทุกครั้ง | สถาปัตยกรรมและการแก้ร่วม | การงดตอบ Track B |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Astra‡ | 88.9% (32/36) | 53.3% (8/15) | 71.1% | 78.4% (40/51) | 84.8% (28/33) | 100.0% (12/12) |
| Claude Opus 5.5 | 69.4% (25/36) | 26.7% (4/15) | 48.1% | 56.9% (29/51) | 72.7% (24/33) | 100.0% (12/12) |
| Gemini 4 Neon | 77.8% (28/36) | 40.0% (6/15) | 58.9% | 66.7% (34/51) | 75.8% (25/33) | 100.0% (12/12) |
| DeepSeek V4 Pro | 75.0% (27/36) | 20.0% (3/15) | 47.5% | 58.8% (30/51) | 63.6% (21/33) | 91.7% (11/12) |
| Qwen3-Coder-Next | 13.9% (5/36) | 0.0% (0/15) | 6.9% | 9.8% (5/51) | 15.2% (5/33) | 66.7% (8/12) |

‡ ทดสอบใหม่หลังจากแก้ไขเครื่องมือที่ใช้ร่วมกัน โจทย์ที่ต้องแก้สถาปัตยกรรมอย่างเดียวหรือแก้ร่วมกับน้ำหนักมีทั้งหมด 11 โจทย์ รวม 33 ครั้งต่อเอเจนต์ ส่วน FWSP และ LoRA แบบใช้ตัวอย่างน้อย ซึ่งใช้สถาปัตยกรรมคงที่ ทดสอบวิธีละหนึ่งครั้งต่อโจทย์และไม่ผ่านทั้ง 11 โจทย์ เราใช้ LoRA เป็นวิธีเปรียบเทียบที่อาศัยเกรเดียนต์

## เริ่มใช้งาน

ใช้เพียง Python และ NumPy เพื่อคำนวณค่าต่าง ๆ ในตารางที่ 1 และช่วงความเชื่อมั่นแบบบูตสแตรปสำหรับข้อมูลจับคู่จาก[คะแนนรายครั้ง](../scores/per_run.csv)

```bash
git clone https://github.com/dengzhe-hou/Model-Space-Programming.git
cd Model-Space-Programming
python -m pip install numpy
python msp_bench/aggregate/recount_tier1.py
python msp_bench/aggregate/assemble_paper_receipt.py
```

คลังนี้เก็บโค้ดที่ใช้ในการทดลองสำหรับบทความ การประเมินให้ครบทั้งสองขั้นต้องใช้ Linux, GPU, Apptainer 1.5.3 หรือ bubblewrap และเนมสเปซเครือข่าย บางสคริปต์ยังอาศัยโครงสร้างไดเรกทอรีของห้องปฏิบัติการเดิม ดูรายละเอียดใน [STATUS.md](../STATUS.md)

## ดาวน์โหลดข้อมูล

ดาวน์โหลดชุดปรับเทียบ ชุดทดสอบ คำตอบสำหรับให้คะแนนของ Track B และคะแนนรายครั้งจาก Hugging Face

```bash
python -m pip install huggingface_hub
hf download dengzhe-hou/Model-Space-Programming --repo-type dataset --local-dir msp_bench_data
```

เนื่องจากคำตอบของชุดทดสอบ Track B เปิดเผยต่อสาธารณะแล้ว จึงไม่สามารถใช้การแบ่งข้อมูลเดิมเพื่อประเมินแบบปกปิดคำตอบได้อีก โปรดดาวน์โหลดโมเดลแกนหลักที่ผ่านการฝึกมาแล้วแยกต่างหากตามแหล่งที่มาและเวอร์ชันที่ระบุใน `manifest.json` ของชุดข้อมูล สำหรับ Track A เราให้เฉพาะ[สคริปต์เตรียมข้อมูล](../tasks/track_a) โดยต้องดาวน์โหลดข้อมูลจากแหล่งต้นทางแต่ละแห่ง

## ชุมชน

[คู่มือการมีส่วนร่วมและส่งผล](../CONTRIBUTING.md) · [แม่แบบงาน](../community/task_template/) · [แจ้งข้อผิดพลาด](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=correction.yml) · [เสนอวิธีใหม่](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=method.yml) · [เสนองานใหม่](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=task.yml) · [ผลจากชุมชน](https://dengzhe-hou.github.io/Model-Space-Programming/#community)

## สัญญาอนุญาต

โค้ดอยู่ภายใต้สัญญาอนุญาต [MIT](../LICENSE) และข้อมูล MSP-Bench อยู่ภายใต้ [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ส่วน[เนื้อหาของบุคคลที่สาม](../THIRD_PARTY.md) ยังคงใช้สัญญาอนุญาตเดิม

[คู่มือภาษาอังกฤษฉบับเต็ม วิธีสร้างรูปในบทความ และการอ้างอิง](../README.md) · [แจ้งปัญหา](https://github.com/dengzhe-hou/Model-Space-Programming/issues)
