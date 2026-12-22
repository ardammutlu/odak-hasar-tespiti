# ODAK — Afet Sonrası Bina Hasarı, Belirsizlik ve Yol Risk Haritası

BIL028 Görüntü İşleme · Ödev 2 + Proje prototipi. Makale (TR/EN) ve deney raporu ayrıca BYS'ye yüklenmiştir.

**Demo videosu:** https://youtu.be/LZ0UJQjhLQc

Temel makale: Hertel vd. (2025), *BayeSiamMTL*, JAG 143, 104759 — DOI: 10.1016/j.jag.2025.104759

Kullanıcı afet öncesi ve sonrası uydu görüntüsünü verir. Prototip şunları gösterir:
1. **Hasar haritası.** Hafif öğrenci model (Siyam Fast-SCNN + CORAL) her pikseli hasarsız, hasarlı ya da yıkık olarak sınıflar.
2. **Belirsizlik haritası.** 10 MC Dropout geçişinden karşılıklı bilgi (epistemik) ve tahmin entropisi hesaplanır.
3. **Yol risk haritası.** Hasarlı ve yıkık binaların çevresinde enkaz tamponu oluşturulur ve OSM yol tamponuyla kesiştirilir. Her yol için R oranı hesaplanır ve yol kırmızı, sarı ya da yeşil olarak boyanır.
4. **Güvenli rota.** Kırmızı yollar graftan çıkarılır ve rota Dijkstra ile hesaplanır.
5. **Telefonda çalıştırma.** Aynı model ONNX olarak telefonun tarayıcısında, onnxruntime-web ile çalışır. Bu sayfa uç cihaz FPS ölçümü için kullanılır.

## Ekip

**ODAK** — BIL028 Görüntü İşleme, Bilgisayar Mühendisliği Bölümü, Sakarya Uygulamalı Bilimler Üniversitesi

- Arda Mutluşahinoğlu ([@ardammutlu](https://github.com/ardammutlu))
- Elif Yaren Talaz ([@elifyarentalaz](https://github.com/elifyarentalaz))
- Kübra Kurban ([@kubra14](https://github.com/kubra14))
- Büşra Hilal Uysal ([@busrahilal](https://github.com/busrahilal))

## Kurulum

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma

```bash
streamlit run app.py --server.address 0.0.0.0
```

Bilgisayarda http://localhost:8501 adresini açın. Telefondan açmak için ④ sekmesindeki QR kodu okutun; telefon aynı Wi-Fi ağında olmalı.

Telefonda modelin kendisini çalıştırmak için:

```bash
python export_onnx.py
python -m http.server 8502 --directory mobile
```

Ardından telefonda `http://<bilgisayar-IP>:8502` adresini açın. Sayfa onnxruntime-web'i CDN'den yüklediği için telefonun internet bağlantısı olmalı.

## Veri

- `data/examples/` klasörüne xBD dosyalarını koyun: `<sahne>_pre_disaster.png`, `<sahne>_post_disaster.png`, `<sahne>_post_disaster.json`.
- **Yol risk haritası için JSON gereklidir.** xBD PNG dosyaları coğrafi bilgi içermez. Piksel koordinatından boylam/enleme geçiş, etiketteki `xy` ↔ `lng_lat` bina köşe çiftlerinden en küçük kareler yöntemiyle kestirilir (`odak/geo.py: fit_pixel_to_lnglat`).
- OSM yol ağı ilk çalıştırmada indirilir ve `data/cache/*.graphml` olarak saklanır. Depodaki üç örnek sahnenin yol ağları önbellekte hazırdır; bu sahneler internetsiz çalışır.

## Eğitim ve deneyler

Tamamı tek komutla: `bash run_all.sh`. Kısa bütçe için: `EPOCHS=15 STEPS=300 bash run_all.sh`. Adımlar şunlar:

| # | Komut | Ne yapar |
|---|---|---|
| 0 | `python prepare_xbd.py --xbd <xBD>` | Bina ve hasar maskelerini çizer; train/val/test listesini oluşturur. Alt küme için `--disasters` ve `--max-per-disaster` kullanın |
| 0b | `python sam2_masks.py` | SAM 2 ile keskinleştirilmiş eğitim maskelerini üretir (yalnızca train/val). İsteğe bağlı; hiçbir raporlanan deneyde kullanılmadı |
| 1 | `train_teacher.py --stage seg` | Öğretmen UNet'ini bina bölütlemesi için eğitir. Makaleye uygun veri OpenEarthMap'tir (`--oem`); yoksa `--seg-data xbd` kullanın |
| 2 | `train_teacher.py --stage det` | Deney 1: deterministik fark kod çözücüsünü eğitir |
| 3 | `train_teacher.py --stage bayes --finetune-unet` | Deney 3: MOPED (δ=0.5) ile Bayesyen Flipout ve çok görevli ince ayar |
| 4 | `make_soft_labels.py` | Öğretmenden MC örneklemesiyle yumuşak etiket üretir (KD için; raporlanan deneylerde `--T 30`) |
| 5 | `train.py` | Öğrenciyi eğitir. 4 ablasyon koşulu aşağıda |
| 6 | `evaluate.py` | Piksel F1, ECE, NLL, karmaşıklık matrisi ve hız ölçer; `results.json`'u günceller |
| 7 | `plots.py` | Makale için 9 grafik üretir (PDF ve PNG) |

Ablasyon koşulları:

| Koşul | Bayraklar |
|---|---|
| 1. Baseline | `--head ce` |
| 2. KD + CE | `--head ce --soft …` |
| 3. KD + CORAL | `--head coral --soft …` |
| 4. CORAL (KD yok) | `--head coral` |

Hiperparametre varsayılanları Hertel vd. Tablo 3'ten alındı: Adam 1e-3, plato durumunda ×0.5 (sabır 5), en fazla 50 epoch, erken durdurma 10, batch 16, seed 11, 100 MC örneği. Raporlanan deneyler hesaplama bütçesi nedeniyle `run_m2.sh` ile kısaltılmış eğitimle (öğretmen 10+10+8 epoch × 200 adım, öğrenciler 15 epoch × 300 adım) Apple M2 üzerinde yapıldı.

### Tam veri ve 3 tohumla deneyler (Google Colab)

[`colab/ODAK_dergi.ipynb`](https://colab.research.google.com/github/ardammutlu/odak-hasar-tespiti/blob/main/colab/ODAK_dergi.ipynb) defteri bütün deneyleri T4 GPU'da çalıştırır. Kayıtlar Google Drive'a yazılır; oturum kapanırsa eğitim kaldığı yerden devam eder. Bu deneylerde öğretmenin 3. aşaması (ince ayar) 1e-3 yerine 1e-4 öğrenme oranıyla yapılır ve model 2. aşamadaki gibi doğrulama hasar kaybına göre seçilir; 1e-3 küçük bir doğrulama denemesinde hasar F1'ini düşürdü. Aynı işi komut satırından yapmak için:

```bash
python prepare_xbd.py --xbd <xBD> --out data/xbd_prep --train-splits train --val-mode region
for s in 11 22 33; do python run_seed.py --seed $s --store sonuc; done
python journal_stats.py --dir sonuc/results
```

- `run_seed.py`: bir tohum için öğretmen (3 aşama), yumuşak etiketler, 4 öğrenci ve resmî test bölümünün tamamında ölçüm.
- `--val-mode region`: doğrulama görüntüleri eğitimden ayrı coğrafi hücrelerden seçilir. `overlap.json`, test ve eğitim karolarının yerde ne kadar örtüştüğünü raporlar.
- `evaluate_full.py`: görüntü başına istatistik saklar. `journal_stats.py`: tohumlar üzerinden ortalama ± std, bölge kümeli bootstrap ile %95 güven aralığı ve eşleştirilmiş farklar.

### Öğretmen hakkında: BayeSiamMTL kodu yayımlanmadı

Temel makalede kod veya ağırlık paylaşılmamıştır; "Data availability" bölümü yalnızca veri setlerinden söz eder. Öğretmen bu yüzden makaledeki tanımdan yeniden kurulmuştur (`odak/teacher.py`). Makalede belirtilmeyen ya da bilinçli olarak farklı yapılan noktalar:
- UNet kanal yapısı makalede belirtilmemiştir. (16, 32, 64, 128, 192) seçilmiştir: deterministik model 2,76 M parametre (makalede 2,7 M) ve tek geçişte 6,05 GMAC. Makaledeki "19.7 GFLOPs" değerinin sayım yöntemi belirtilmemiştir.
- Kod çözücünün tamamı Bayesyen yapılmıştır; toplam 4,05 M parametre. Makaledeki Bayesyen uzantı +0,6 M'dir ve hangi katmanların Bayesyen olduğu belirtilmemiştir.
- Kod çözücü, bottleneck farkına ek olarak ara seviyelerde |fark| atlamaları kullanır.
- KL katsayısı 1/N'dir (N = eğitim karosu sayısı); makalede yalnızca "ölçeklenmiş KL" yazar.
- Normalizasyon ImageNet istatistikleriyle yapılır; makale veri setinin kendi ortalama ve standart sapmasını kullanır.
- Bina bölütleme ön eğitimi OpenEarthMap yerine xBD afet öncesi görüntüleriyle yapılmıştır.
- Veri bölümlemesi: makale olay başına %20 test ayırır (ek materyal); burada resmi xBD test bölümü kullanılmıştır.

### Karşılaştırmada kullanılan temel makale değerleri

Hertel vd.'nin %78,4 değeri 4 sınıflı şemada ölçülen xView2 skorudur (Tablo 5; 0.3·F1_loc + 0.7·harmonik F1_dmg) ve 3 sınıflı ağırlıklı F1 ile karşılaştırılmamalıdır. Bu çalışmanın 3 sınıflı şemasının karşılığı Tablo 4'teki Deney 3 değerleridir: F1 ağırlıklı %89,4, F1 makro %83,8; sınıf bazında hasarsız %94,1, hasarlı %69,7, yıkık %87,5.

Hertel vd. tartışma (5.2) ve sonuç bölümlerinde sıralı (ordinal) bir kayıp fonksiyonunu gelecek çalışma olarak önermektedir; CORAL kaybı bu öneriden hareketle eklenmiştir.

### Özet sonuçlar (xBD beş afet alt kümesi, resmi test bölümü)

| Model | F1 ağırlıklı | F1 makro | ECE | NLL | Hız (Apple M2) |
|---|---|---|---|---|---|
| BayeSiamMTL (özgün makale, 100 MC) | 89,4 | 83,8 | – | – | – |
| BayeSiamMTL (yeniden kurulum, 100 MC) | 65,7 | 49,9 | 0,105 | 0,627 | 0,64 FPS (GPU) |
| Öğrenci KD + CORAL (10 MC) | 67,3 | 50,6 | 0,120 | 0,579 | 22,52 FPS (GPU, batch'li MC) |
| Ablasyon: KD'siz temel öğrenci (CE) | 67,1 | 54,7 | 0,009 | 0,525 | – |
| Ablasyon: KD + CE | 66,3 | 52,0 | 0,127 | 0,631 | – |

Ayrıntılı tablolar `results/results.json` ve `results/eval_*.json` dosyalarında, grafikler `results/figures/` (TR) ve `results/figures_en/` (EN) klasörlerindedir.

## Ağırlıklar ve prototip

Eğitilmiş ağırlıklar depoda hazırdır; prototipi denemek için eğitim gerekmez.

| Dosya | Model |
|---|---|
| `checkpoints/teacher.pt` | Öğretmen: BayeSiamMTL yeniden kurulumu (4,05 M parametre, 100 MC) |
| `checkpoints/s1_baseline.pt` | Ablasyon 1: KD'siz temel öğrenci (CE) |
| `checkpoints/s2_kd_ce.pt` | Ablasyon 2: KD + CE |
| `checkpoints/s3_kd_coral.pt` | Ablasyon 3: KD + CORAL (önerilen öğrenci) |
| `checkpoints/student.pt` | Uygulamanın varsayılanı; `s3_kd_coral.pt` ile aynı model |
| `mobile/student.onnx` | Önerilen öğrencinin ONNX hâli (MC Dropout açık), telefon sayfası için |

- Uygulama açılışta `student.pt` ile başlar; kenar çubuğundan diğer modeller seçilerek karşılaştırılabilir. Makaledeki hız için "MC geçişlerini tek batch'te çalıştır" seçeneğini açın.
- `data/examples/` altında üç xBD örnek sahnesi, `data/cache/` altında bu sahnelerin OSM yol ağları vardır; demo internetsiz çalışır.
- `run_all.sh` yeniden eğitimde modelleri bu adlarla `checkpoints/` klasörüne kopyalar. Ağırlık yoksa model rastgele ağırlıklarla çalışır ve arayüz bir uyarı gösterir.

## Sonuç tabloları

Uygulamanın ③ sekmesi `results/results.json` dosyasından karşılaştırma, ablasyon ve hız tablolarını gösterir. Aynı sekmedeki "Ölç" butonu çalıştırılan cihazda hız ölçümü yapar:
- Ölçüm koşulu: 256×256 karo, batch=1, T=1 ve T=10. T=10 hem ardışık geçişlerle hem tek batch ile ölçülür.
- "Kaydet" butonu ölçümü tabloya ekler.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `app.py` | Streamlit arayüzü (4 sekme) |
| `odak/model.py` | Siyam Fast-SCNN, McDropout, CORAL başlığı, parametre/GMAC sayımı |
| `odak/inference.py` | MC çıkarımı, belirsizlik, 256/128 çakışmalı karo, hız ölçümü |
| `odak/geo.py` | Afin dönüşüm, maskeden poligona geçiş, enkaz/yol tamponu, R oranı, rota |
| `odak/teacher.py` | BayeSiamMTL yeniden kurulumu (UNet + Bayesyen fark kod çözücü, MOPED/Flipout) |
| `odak/data.py` | xBD karo yükleyici (aşırı örnekleme, veri artırımı, KD etiketleri) ve OEM yükleyici |
| `odak/losses.py`, `odak/metrics.py` | CORAL/CE/KD kayıpları; piksel F1, ECE, NLL |
| `odak/checkpoint.py`, `odak/train_utils.py` | Kontrol noktası biçimi ve ortak eğitim döngüsü |
| `prepare_xbd.py`, `sam2_masks.py` | Veri hazırlama ve SAM 2 maskeleri |
| `train_teacher.py`, `make_soft_labels.py`, `train.py` | Öğretmen, yumuşak etiketler, öğrenci |
| `evaluate.py`, `plots.py`, `run_all.sh` | Değerlendirme, makale grafikleri, tüm hat |
| `export_onnx.py` | MC Dropout açık ONNX dışa aktarımı ve doğrulaması |
| `mobile/index.html` | Telefonda çalışan onnxruntime-web sayfası |
