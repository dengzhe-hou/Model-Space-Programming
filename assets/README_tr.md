<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="banner-dark.svg">
    <img alt="MSP ile temel modelleri gradyan hesaplamadan onarma" src="banner.svg" width="100%">
  </picture>
</p>

<p align="center"><a href="../README.md">English</a> · <a href="README_zh.md">简体中文</a> · <a href="README_zh-Hant.md">繁體中文</a> · <a href="README_ja.md">日本語</a> · <a href="README_ko.md">한국어</a> · <a href="README_th.md">ภาษาไทย</a> · <b>Türkçe</b></p>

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

**Model-Space Programming (MSP)**, önceden eğitilmiş modelleri parametre gradyanlarını hesaplamadan onarmaya yarar. Bir ajan yalnızca ağırlıkları, yalnızca mimariyi veya ikisini birlikte değiştirebilir. Ayrıca, girdide yeterli kanıt yoksa modelin yanıt vermekten kaçınmasını sağlayabilir.

**MSP-Bench** toplam 23 görev içerir. Track B kapsamındaki 16 görevde hatalar kontrollü koşullarda oluşturulur. Track A kapsamındaki 7 görev ise herkese açık modellerde zaten bulunan hataları ele alır. İlk aşamada yama, ağ erişimi olmayan bir ortamda yalnızca kaynak kod ve kalibrasyon verileri kullanılarak yeniden üretilir. İkinci aşamada yama, modelin özgün kontrol noktasına uygulanır ve değerlendirme için ayrılan verilerle puanlanır.

## 🔥 Haberler

- **2026-12** MSP-Bench v1 verileri, deney kodu ve proje sitesi yayımlandı. ([arXiv:2612.20369](https://arxiv.org/abs/2612.20369))

## Deney sonuçları

Aşağıdaki sonuçlar makaledeki Tablo 1’den alınmıştır. Her ajan her görevde üç kez çalıştırıldı. Onarım puanı, Track A ve Track B onarım başarı oranlarının eşit ağırlıklı ortalamasıdır. Yanıt vermekten kaçınma ayrıca değerlendirilir.

| Ajan | Track B onarım | Track A onarım | Eşit ağırlıklı ortalama | Tüm denemeler | Mimari ve ortak onarım | Track B yanıt vermeme |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Astra‡ | 88.9% (32/36) | 53.3% (8/15) | 71.1% | 78.4% (40/51) | 84.8% (28/33) | 100.0% (12/12) |
| Claude Opus 5.5 | 69.4% (25/36) | 26.7% (4/15) | 48.1% | 56.9% (29/51) | 72.7% (24/33) | 100.0% (12/12) |
| Gemini 4 Neon | 77.8% (28/36) | 40.0% (6/15) | 58.9% | 66.7% (34/51) | 75.8% (25/33) | 100.0% (12/12) |
| DeepSeek V4 Pro | 75.0% (27/36) | 20.0% (3/15) | 47.5% | 58.8% (30/51) | 63.6% (21/33) | 91.7% (11/12) |
| Qwen3-Coder-Next | 13.9% (5/36) | 0.0% (0/15) | 6.9% | 9.8% (5/51) | 15.2% (5/33) | 66.7% (8/12) |

‡ Ortak araç düzeltildikten sonra deneyler tekrarlandı. Yalnızca mimariyi veya hem mimariyi hem de ağırlıkları değiştirmeyi gerektiren 11 görevde ajan başına 33 deneme yapıldı. Mimariyi sabit tutan FWSP ve az örnekli LoRA, görev başına birer kez çalıştırıldı ve bu 11 görevin hiçbirini geçemedi. LoRA, gradyan kullanan bir karşılaştırma yöntemi olarak sunulmuştur.

## Hızlı başlangıç

Yalnızca Python ve NumPy ile [her denemenin puanından](../scores/per_run.csv) Tablo 1’deki değerleri ve eşleştirilmiş bootstrap güven aralıklarını yeniden hesaplayabilirsiniz.

```bash
git clone https://github.com/dengzhe-hou/Model-Space-Programming.git
cd Model-Space-Programming
python -m pip install numpy
python msp_bench/aggregate/recount_tier1.py
python msp_bench/aggregate/assemble_paper_receipt.py
```

Bu depo, makaledeki deneylerde kullanılan kodun arşividir. İki aşamalı değerlendirmenin tamamı için Linux, GPU, Apptainer 1.5.3 veya bubblewrap ve ağ ad alanları gerekir. Bazı betikler hâlâ deneylerin yapıldığı laboratuvarın dizin yapısına bağlıdır. Ayrıntılar için [STATUS.md](../STATUS.md) dosyasına bakın.

## Verileri indirme

Track B kalibrasyon ve test verilerini, puanlamada kullanılan hedefleri ve her denemenin puanını Hugging Face üzerinden indirin.

```bash
python -m pip install huggingface_hub
hf download dengzhe-hou/Model-Space-Programming --repo-type dataset --local-dir msp_bench_data
```

Track B test yanıtları artık herkese açık olduğundan aynı veri bölümleriyle kör değerlendirme yapılamaz. Önceden eğitilmiş omurga modellerini veri kümesindeki `manifest.json` dosyasında belirtilen kaynaklardan ve belirtilen sürümlerde ayrıca indirin. Track A için yalnızca [veri hazırlama betikleri](../tasks/track_a) sunulur. Verileri özgün kaynaklarından almanız gerekir.

## Topluluk

[Katkı rehberi ve sonuç gönderimi](../CONTRIBUTING.md) · [Görev şablonu](../community/task_template/) · [Hata bildir](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=correction.yml) · [Yöntem öner](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=method.yml) · [Görev öner](https://github.com/dengzhe-hou/Model-Space-Programming/issues/new?template=task.yml) · [Topluluk sonuçları](https://dengzhe-hou.github.io/Model-Space-Programming/#community)

## Lisans

Kod [MIT](../LICENSE), MSP-Bench verileri ise [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) lisansıyla yayımlanmıştır. [Üçüncü taraf içerikleri](../THIRD_PARTY.md) özgün lisanslarına tabidir.

[İngilizce tam kılavuz, şekillerin yeniden oluşturulması ve atıf bilgileri](../README.md) · [Sorun bildirin](https://github.com/dengzhe-hou/Model-Space-Programming/issues)
