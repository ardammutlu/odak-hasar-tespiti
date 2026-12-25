# ODAK — Afet Sonrası Bina Hasarı, Belirsizlik ve Yol Risk Haritası

BIL028 Görüntü İşleme · Ödev 2 + Proje prototipi. Makale (TR/EN) ve deney raporu ayrıca BYS'ye yüklenmiştir.

**Demo videosu:** https://youtu.be/LZ0UJQjhLQc · [English README](README_EN.md)

Temel makale: Hertel vd. (2025), *BayeSiamMTL*, JAG 143, 104759 — DOI: 10.1016/j.jag.2025.104759

Kullanıcı afet öncesi ve sonrası uydu görüntüsünü verir. Prototip şunları gösterir:
1. **Hasar haritası.** Hafif öğrenci model (Siyam MobileNetV2, 0,68 M parametre) her pikseli hasarsız, hasarlı ya da yıkık olarak sınıflar.
2. **Belirsizlik haritası.** 10 MC Dropout geçişinden tahmin entropisi ve karşılıklı bilgi (epistemik) hesaplanır. Derecesi en belirsiz %20 bina çerçeve içine alınır; uzman denetimine bunlardan başlanması önerilir.
3. **Yol risk haritası.** Yıkık binaların çevresinde 12,5 m enkaz tamponu oluşturulur ve OSM yol tamponuyla kesiştirilir. Örtülen pay (R) %25'i geçen yollar riskli sayılır. Tampon ve eşik, 6 Şubat 2023 depremlerinde uzmanların işaretlediği kapalı yollarla ayarlandı; arayüzden değiştirilebilir. Yol ağı OpenStreetMap'ten alınır; Kahramanmaraş ve Malatya sahnelerinde ağın deprem öncesindeki hâli kullanılır ve gerçekte kapanan yollar da gösterilir.
4. **Haritanın tahmini doğruluğu.** Kendi kararlarına verdiği ortalama olasılık, hasar etiketi gerekmeden, haritanın ne kadar doğru olduğunu gösterir. xBD'nin test afetlerinde ölçülen doğruluktan ortalama 2 puan ayrılmıştır (`event_selfcheck.py`); modelin hiç görmediği 12 afette ise ortalama 12 puan. Yeni bir afette bu sayıya tek başına güvenilmemelidir. %80'in altında arayüz uyarı verir.
5. **Saha bilgisiyle düzeltme.** Rastgele seçilen birkaç binanın (örneğin 25) sahadaki durumu girilir. Harita bu bilgiyle yeniden ayarlanır; ağ yeniden eğitilmez ve hesap birkaç milisaniye sürer. Hiç görülmemiş 12 afette doğru derecelendirilen bina payı ortalama %72'den %80'e çıkmış, modelin kendi doğruluk tahminindeki hata 12 puandan 4 puana inmiştir (`field_reports.py`).
6. **Güvenli rota.** Haritada tıklanan iki nokta arasında en kısa rota ve riskli yollardan kaçınan rota Dijkstra ile hesaplanır.
7. **Telefon sürümü.** Aynı model ONNX olarak telefonun tarayıcısı için hazırlandı (onnxruntime-web); görüntü cihazdan çıkmaz. Sayfa bilgisayarın tarayıcısında denendi. Gerçek bir telefondaki hız henüz ölçülmedi; sayfadaki **Hız testi** bunun içindir.

Arayüz ve telefon sayfası Türkçe ve İngilizcedir (adresin sonuna `?lang=en` eklenebilir).

## Resmî xBD test bölümünün tamamında sonuçlar

933 görüntü çifti, on afet, üç sınıf; tohumların ortalaması ± standart sapması. Bütün modeller aynı çıkarım kuralıyla ölçüldü (10 MC geçişi, öğretmende 100; sınıf oranı düzeltmesi). Ortak ayar: önerilen öğrencinin ayarıyla yeniden eğitilmiş.

<!-- tablo -->
| Model | Parametre (M) | GMAC / geçiş | Ağırlıklı F1 | Makro F1 | Bina F1 | Resmî xView2 puanı |
|---|---|---|---|---|---|---|
| BayeSiamMTL, yeniden kurulum (100 geçiş) | 4,05 | 6,05 | 56,9 ± 1,4 | 44,3 ± 1,8 | 77,2 ± 1,0 | – |
| BayeSiamMTL, ortak ayar (100 geçiş) | 4,05 | 6,05 | 64,1 ± 0,4 | 55,6 ± 0,6 | 79,8 ± 0,4 | 51,1 ± 0,4 |
| Fast-SCNN (CE) | 1,24 | 0,43 | 66,6 ± 0,9 | 60,4 ± 0,9 | 75,2 ± 0,9 | – |
| Fast-SCNN + KD | 1,24 | 0,43 | 54,9 ± 0,2 | 41,5 ± 0,4 | 74,4 ± 0,7 | – |
| Fast-SCNN + CORAL | 1,24 | 0,43 | 60,6 ± 1,1 | 50,9 ± 1,7 | 74,1 ± 1,4 | – |
| Fast-SCNN + KD + CORAL | 1,24 | 0,43 | 56,4 ± 0,3 | 43,7 ± 0,9 | 75,7 ± 0,1 | – |
| Fast-SCNN, ortak ayar | 1,24 | 0,43 | 67,0 ± 0,2 | 60,6 ± 0,3 | 75,2 ± 0,1 | 60,0 ± 0,7 |
| FC-Siam-conc | 1,55 | 4,15 | 41,7 ± 1,0 | 26,1 ± 4,0 | 56,2 ± 1,1 | 31,4 ± 0,9 |
| TinyCD | 0,29 | 0,83 | 72,7 ± 0,4 | 68,1 ± 0,4 | 80,6 ± 0,4 | 68,6 ± 0,1 |
| Önerilen öğrenci, ön eğitimsiz | 0,68 | 0,43 | 70,7 ± 0,4 | 65,2 ± 0,5 | 78,7 ± 0,3 | 64,8 ± 0,3 |
| **Önerilen öğrenci** | 0,68 | 0,43 | 77,3 ± 0,0 | 72,8 ± 0,2 | 83,6 ± 0,1 | 72,9 ± 0,3 |
| Önerilen öğrenci, 3 ağ birlikte | 2,05 | 0,43 | 77,4 | 73,1 | 83,8 | 73,1 |
| Önerilen + KD | 0,68 | 0,43 | 77,2 ± 0,0 | 72,9 ± 0,1 | 83,7 ± 0,0 | 73,0 ± 0,2 |
| Önerilen + CORAL | 0,68 | 0,43 | 76,3 ± 0,1 | 71,5 ± 0,1 | 84,0 ± 0,1 | 71,4 ± 0,2 |
| Önerilen + KD + CORAL | 0,68 | 0,43 | 76,7 ± 0,1 | 71,8 ± 0,0 | 84,2 ± 0,0 | 72,1 ± 0,4 |
| ConvNeXt-Tiny (öğretmen) | 30,19 | 6,80 | 80,2 ± 0,0 | 76,0 ± 0,2 | 86,4 ± 0,0 | 75,8 ± 0,1 |
<!-- /tablo -->

Düzeltme, öğretmenin ilk eğitimine ve KD ya da CORAL ile eğitilen öğrencilere uygun değildir; düzeltmesiz sonuçlar makalededir.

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

`requirements.txt` içindeki sürümler sabittir ve Python 3.12 ile denenmiştir.

## Çalıştırma

```bash
python self_test.py                      # isteğe bağlı, 1 dakika: ağırlıklar, puanlama, yol kuralı ve telefon ağı
streamlit run app.py --server.address 0.0.0.0
```

Bilgisayarda http://localhost:8501 adresini açın. Telefondan açmak için ④ sekmesindeki QR kodu okutun; telefon aynı Wi-Fi ağında olmalı.

Telefonda modelin kendisini çalıştırmak için:

```bash
python export_onnx.py
python -m http.server 8502 --directory mobile
```

Ardından telefonda `http://<bilgisayar-IP>:8502` adresini açın. Sayfadaki **Hız testi** düğmesi görüntü istemeden tek geçişin ve 10 geçişin süresini ölçer. Sayfa onnxruntime-web'i CDN'den yüklediği için telefonun internet bağlantısı olmalı.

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

[`colab/ODAK_dergi.ipynb`](https://colab.research.google.com/github/ardammutlu/odak-hasar-tespiti/blob/main/colab/ODAK_dergi.ipynb) defteri bütün deneyleri Colab'ın ekran kartında (T4, L4 ya da A100) çalıştırır. Kayıtlar Google Drive'a yazılır; oturum kapanırsa eğitim kaldığı yerden devam eder. Bu deneylerde öğretmenin 3. aşaması (ince ayar) 1e-3 yerine 1e-4 öğrenme oranıyla yapılır ve model 2. aşamadaki gibi doğrulama hasar kaybına göre seçilir; 1e-3 küçük bir doğrulama denemesinde hasar F1'ini düşürdü. Aynı işi komut satırından yapmak için:

```bash
python prepare_xbd.py --xbd <xBD> --out data/xbd_prep --train-splits train --val-mode region
for s in 11 22 33; do python run_seed.py --seed $s --store sonuc; done
python journal_stats.py --dir sonuc/results
```

- `run_seed.py`: bir tohum için öğretmen (3 aşama), yumuşak etiketler, 4 öğrenci ve resmî test bölümünün tamamında ölçüm.
- `--val-mode region`: doğrulama görüntüleri eğitimden ayrı coğrafi hücrelerden seçilir. `overlap.json`, test ve eğitim karolarının yerde ne kadar örtüştüğünü raporlar.
- `evaluate_full.py`: görüntü başına istatistik saklar. `journal_stats.py`: tohumlar üzerinden ortalama ± std, bölge kümeli bootstrap ile %95 güven aralığı ve eşleştirilmiş farklar.

### İkinci tur: önceden eğitilmiş hafif öğrenci

Fast-SCNN öğrencinin en büyük hatası bina piksellerini kaçırmaktı. İkinci turda kodlayıcı, ImageNet ile önceden eğitilmiş MobileNetV2'nin ilk katmanlarıdır (1/16 çözünürlükte kesilir) ve çıktı 1/8 yerine 1/4 çözünürlüktedir: 0,68 M parametre, geçiş başına 0,43 GMAC. Ağlar xBD'nin dört özgün hasar derecesiyle eğitilir ve tek çıkarımdan iki sonuç alınır: üç sınıf (az ve ağır hasarın olasılıkları toplanır; `<model>.npz`) ve resmî dört sınıflı xView2 puanı (`<model>_4.npz`).

```bash
python prepare_xbd.py --xbd <xBD> --out data/xbd_prep4 --train-splits train --val-mode region --classes 4   # resmî 4 derece
python run_v2.py --seed 11 --store sonuc --tune                                       # eğitim ayarı, bir kez, yalnızca doğrulama bölümünde -> sonuc/recipe.json
for s in 11 22 33; do
  python run_v2.py --seed $s --store sonuc --retest                                     # 1. turun modelleri, aynı çıkarım kuralıyla
  python run_v2.py --seed $s --store sonuc --targets <xBD>/test/targets
done
python run_v2.py --seed 11 --store sonuc --targets <xBD>/test/targets --ensemble 11 22 33   # üç ağ birlikte: aynı 10 geçiş ağlara bölünür
python journal_stats.py --dir sonuc/results_v2      # üç sınıf: F1, ECE, sınıf bazlı ECE, NLL, belirsizliğin hataları gösterme gücü
python journal_stats.py --dir sonuc/results_v2 --ortusmesiz data/xbd_prep/overlap.json   # duyarlılık: eğitim alanıyla örtüşen 48 test karosu olmadan
python xview2_stats.py --dir sonuc/results_v2       # resmî xView2 puanı
python event_selfcheck.py --dirs test=sonuc/results_v2 --out sonuc/results_v2/selfcheck.json   # model, bir afetteki doğruluğunu etiketsiz tahmin edebiliyor mu
mkdir -p results/dergi && cp sonuc/results_v2/summary.json sonuc/results_v2/xview2.json results/dergi/   # uygulamanın ③ sekmesi
```

Colab'da hepsini 9. hücre (`colab/ikinci_tur.py`) yapar ve kesilirse kaldığı yerden devam eder; L4 ve A100'de tohumlar yan yana çalışır. `--tune`, öğrenciyi sırayla üç ayarla (temel, güçlü veri artırma, iki kat uzun eğitim) eğitir; bir değişiklik, doğrulamadaki ağırlıklı ve makro F1 ortalamasını 0,3 puandan fazla artırırsa benimsenir ve bütün sonraki eğitimlerde kullanılır. Test bölümüne bakılmaz. Bütün modeller aynı çıkarım kuralıyla ölçülür:
- **Her MC geçişinde başka bir görünüm** (`--views`): karo her geçişte çevrilir ya da döndürülür ve karo ızgarası kaydırılır. Hesap yükü değişmez.
- **Sınıf oranı düzeltmesi** (`class_prior.py`): eğitimde hasarlı bölgeler daha sık örneklendiği için model hasarı abartır. Olasılıklar, doğal ve örneklenen sınıf oranlarının bölümüyle çarpılır. Oranlar yalnızca eğitim bölümünden hesaplanır; doğrulama ya da test etiketiyle ayarlanan bir değer yoktur. Düzeltmeden önceki sonuçlar da saklanır. Düzeltme xBD'de yarar sağlar; hiç görülmemiş 12 afette ise ağırlıklı ve makro F1'i ortalama 3 puan düşürmüştür. Yeni bir afette, saha bildirimi gelene kadar düzeltmesiz sonuç daha uygundur (uygulamada kapatılabilir).
- **Resmî xView2 puanında karar ağırlıkları** (`decision_weights.py`): bu puan dört derecenin F1'inin harmonik ortalamasıdır ve en seyrek dereceye (az hasarlı) çok duyarlıdır. Yalnızca bu ölçüt için derece olasılıkları, doğrulama bölümünde seçilen ağırlıklarla çarpılır. Ham kararın ve sınıf oranı düzeltmesinin puanı da raporlanır.
- **xView2 puanının iki sayımı**: resmî sayımda ağın kaçırdığı bina pikselleri kendi derecelerinin hatasıdır (`x2_dec`). MambaBDA'nın açık kodu hasarı kaçırılanlar dâhil bütün bina piksellerinde değerlendirir; bu sayım daha yüksek değer verir (`x2t_dec`). `evaluate_full.py --targets` ikisini de yazar. Yayımlanmış MambaBDA sonuçları yalnızca ikinci sayımla karşılaştırılmalıdır.
- Bu ağlarda son adımın ağırlıkları (üstel hareketli ortalama) kullanılır; en iyi epoch seçilmez.
- **Karşılaştırma ağları** (`b1_fcsiam`, `b2_tinycd`; `odak/baselines.py`): değişim tespitinde yayımlanmış iki küçük ağ, FC-Siam-conc (Daudt vd., 2018; 1,55 M parametre) ve TinyCD (Codegoni vd., 2023; 0,29 M). Makaleleri ve yazarlarının açık kodu izlenerek yeniden yazılmıştır; yalnızca son katmanları değişmiştir (bir bina çıktısı ve dört hasar derecesi). Veri, kayıp, eğitim ayarı ve çıkarım kuralı önerilen öğrencininkiyle aynıdır; ayar bu ağlar için ayrıca aranmamıştır.
- **Ortak ayarla yeniden eğitim** (`f1_fast`, `f2_teacher`): birinci turun Fast-SCNN öğrencisi ve Bayesyen öğretmeni bu turun ayarıyla, dört dereceyle yeniden eğitilir. Böylece kazancın ne kadarının eğitim ayarından, ne kadarının mimariden, ne kadarının ön eğitimden geldiği ayrılır. Öğretmenin üçüncü aşamasının öğrenme oranını ilk çalıştırılan tohum, doğrulama bölümünde bir kez seçer (`recipe_teacher.json`).
- **Üç ağ birlikte** (`--ensemble`): 10 geçiş, önerilen öğrencinin üç tohumuna sırayla dağıtılır. İşlem sayısı tek ağdaki gibidir, saklanan parametre üç katına çıkar (2,05 M). Sonuç `results_v2/topluluk` klasörüne yazılır; tek model olduğu için standart sapması yoktur.

### Görülmemiş 12 afette sınama

```bash
python prepare_ebd.py --out data/ebd                                # EBD veri seti, 14,5 GB indirir (yalnızca birkaç olay: --events EARTHQUAKE-TURKEY HURRICANE-IDA)
for s in 11 22 33; do python run_v2.py --seed $s --store sonuc --unseen data/ebd; done
python run_v2.py --seed 11 --store sonuc --ensemble 11 22 33 --unseen data/ebd
python unseen_stats.py --dir sonuc/results_v2_unseen                # afet bazında, toplu ve olay ortalaması
# 2023 Türkiye depremlerinin 944 çiftinin tamamı: yayımlanmış MambaBDA sonucuyla aynı çiftler
python prepare_ebd.py --out data/ebd_tr --events EARTHQUAKE-TURKEY
for s in 11 22 33; do python run_v2.py --seed $s --only m1_ce --store sonuc --unseen data/ebd_tr --per-event 0 --unseen-out results_v2_unseen_tr; done
python unseen_stats.py --dir sonuc/results_v2_unseen_tr
python event_selfcheck.py --dirs test=sonuc/results_v2 gorulmemis=sonuc/results_v2_unseen --out sonuc/results_v2/selfcheck.json
```

Sahadan gelen birkaç bina bilgisinin etkisi, bina bina sonuç tablolarında ölçülür:

```bash
python field_reports.py --tables sonuc/results_v2/buildings --prior sonuc/prior.json --roads data/roads --out sonuc/results_v2/field_reports.json
```

Bina tablolarını, etiketsiz uyarlamayı (`odak/adapt.py`), daha çok afetle eğitimi (`prepare_folds.py`) ve karşılaştırmalarını (`fold_stats.py`) tek komut üretir. Colab'da 9. hücreden sonra 11. hücre bunu çalıştırır; sonuçlar `results_v2/yeni/` klasörüne yazılır:

```bash
bash colab/yeni_afet.sh 11 22 33
```

<!-- kat -->
Eğitime altı afet daha eklendiğinde (`prepare_folds.py`, üç tohum), iki ağın da görmediği afetlerde ağırlıklı F1 ortalama %55,0 düzeyinden %63,6 düzeyine, bina F1'i %78,1 düzeyinden %84,0 düzeyine çıktı; ağırlıklı F1 12 afetin 11 tanesinde arttı. 25 saha bildirimiyle binaların %84,1 kadarının derecesi doğru oldu (yalnız xBD ile eğitilen ağda %79,9). Buna karşılık yıkık sınıfının yakalaması ortalama %32,7 düzeyinden %27,2 düzeyine indi.
<!-- /kat -->

EBD'nin 12 afeti xBD'de yoktur. Afetlerin görüntü sayısı 434 ile 5.641 arasında değiştiği için her afetten sabit tohumla rastgele 300 çift alınır (toplam 3.600); bütün modeller aynı çiftlerde sınanır. Modeller uyarlanmadan, sınıf oranı düzeltmesi ve karar ağırlıkları xBD'de seçildiği gibi kullanılır. EBD'nin etiketleri, xBD ile ön eğitilmiş bir modelin çıktısının insan denetimiyle düzeltilmesiyle üretilmiştir; elle çizilmiş referans değildir. Colab'da bu adımı 9. hücre en sonda yapar.

### Yol riski kuralının gerçek kapanmalarla ölçümü

```bash
python evaluate_roads.py                                   # data/roads/*.json.gz -> results/road_validation.json
python plot_roads.py --out results/figures --lang tr
python compare_road_rules.py                               # öğrenen modeller ve kısa dilimler, aynı uzunlukta -> results/road_alternatives.json
```

Kural, 6 Şubat 2023 depremlerinden sonra beş kentte (Kahramanmaraş, Malatya, Kırıkhan, Erdemoğlu, Elbistan) uzmanların işaretlediği 163 kapalı yola karşı ölçüldü. Girdi olarak uzmanların hasar haritası kullanıldı; modelin kendi haritasıyla sınama `evaluate_event.py` ile yapılır. Her kentin tamponu ve eşiği diğer dört kentte seçildi:

| Kural | Bulunan kapanma (%95 GA) | İsabet | İşaretlenen yol uzunluğu | Kapalı yoldan geçen rota |
|---|---|---|---|---|
| Kural yok (en kısa rota) | – | – | – | %36,9 |
| İlk ayar (7,5 m / 3 m, R > %50) | %17,2 (9,7–25,3) | %15,6 | %0,3 | %32,1 |
| Ayarlanan (12,5 m / yok, R > %25), seçim ölçütü F2 | %73,0 (64,5–80,3) | %15,4 | %1,6 | %13,6 |

Seçim ölçütü F1 olduğunda (`--beta 1`) bulunan kapanma payı %63,2 (52,7–72,4), isabet %14,8'dir. Yalnızca en yakın yıkık binaya uzaklığa bakan bir kural kapanmaların %72,4'ünü bulur, ancak iki kat fazla yolu (%3,5) %9,5 isabetle işaretler.

Verinin kaynağı ve kısıtları: [`data/roads/README.md`](data/roads/README.md).

### Eğitimde bulunmayan bir olay: 2023 depremleri, görüntüden yol riskine

```bash
python prepare_event.py                                    # Maxar Open Data'dan iki kentin öncesi/sonrası görüntüsü (≈200 MB indirir), hizalama
python evaluate_event.py --ckpt sonuc/runs_v2/seed*/m1_ce/best.pt --prior sonuc/prior.json --out sonuc/results_v2/event.json
```

Model bu görüntülere uyarlanmaz ve hiçbir eşik ayarlanmaz: her OSM bina ayak izinde olasılıkların ortalaması alınır, sınıf oranı düzeltmesi uygulanır, en olası sınıf seçilir; yıkık denen binalar yol kuralına girer. Düzeltmesiz karar da ayrıca ölçülür (`ham`): hasarın yaygın olduğu yerde daha çok yıkık bina bulur, yanlış alarmı da daha çoktur. `data/event/` ayak izlerini ve uzmanların hasar derecelerini içerir, görüntüler depoda yoktur.

### Hız, geçiş sayısı ve şekiller

```bash
python measure_speed.py --ckpt teacher=... s1_baseline=... m1_ce=... --out sonuc/results_v2/speed.json
python evaluate_passes.py --ckpt sonuc/runs_v2/seed*/m1_ce/best.pt --prep data/xbd_prep --prior sonuc/prior.json --out sonuc/results_v2/passes.json
python plot_examples.py --images <xBD>/test --index data/xbd_prep/index.csv --first ... --proposed ... --prior sonuc/prior.json --out sekiller
python plot_journal.py --dir sonuc/results_v2 --out sekiller --lang tr
python make_paper.py --dir sonuc/results_v2 --prior sonuc/prior.json --out <makale klasörü> --lang tr   # metindeki sayılar ve tablolar
```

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

### Ders aşamasının özet sonuçları (beş afet, 80 test görüntüsü)

> Bu tablo ders projesine aittir ve genellenemez. Aynı KD + CORAL öğrencisi, resmî test bölümünün tamamında (933 görüntü, on afet) %51,2 ağırlıklı ve %37,8 makro F1 alır. Güncel sonuçlar tam veri ve üç tohumla yukarıdaki komutlarla üretilir.

| Model | F1 ağırlıklı | F1 makro | ECE | NLL | Hız (Apple M2) |
|---|---|---|---|---|---|
| BayeSiamMTL (yeniden kurulum, 100 MC) | 65,7 | 49,9 | 0,105 | 0,627 | 0,64 FPS (GPU) |
| Öğrenci KD + CORAL (10 MC) | 67,3 | 50,6 | 0,120 | 0,579 | 22,52 FPS (GPU, batch'li MC) |
| Ablasyon: KD'siz temel öğrenci (CE) | 67,1 | 54,7 | 0,009 | 0,525 | – |
| Ablasyon: KD + CE | 66,3 | 52,0 | 0,127 | 0,631 | – |

Ayrıntılı tablolar `results/results.json` ve `results/eval_*.json` dosyalarında, grafikler `results/figures/` (TR) ve `results/figures_en/` (EN) klasörlerindedir.

## Ağırlıklar ve prototip

Eğitilmiş ağırlıklar depoda hazırdır; prototipi denemek için eğitim gerekmez.

| Dosya | Model |
|---|---|
| `checkpoints/student_v2.pt` | Dergi çalışmasının önerilen öğrencisi: MobileNetV2, 0,68 M parametre, 4 hasar derecesi. Uygulamanın varsayılanı. Makaledeki üç eğitimden ilkinin (tohum 11) ağırlığıdır |
| `checkpoints/teacher.pt` | Öğretmen: BayeSiamMTL yeniden kurulumu (4,05 M parametre, 100 MC) |
| `checkpoints/s1_baseline.pt` | Ablasyon 1: KD'siz temel öğrenci (CE) |
| `checkpoints/s2_kd_ce.pt` | Ablasyon 2: KD + CE |
| `checkpoints/s3_kd_coral.pt` | Ablasyon 3: KD + CORAL (ders projesinin önerilen öğrencisi) |
| `checkpoints/student.pt` | Ders projesinin öğrencisi; `s3_kd_coral.pt` ile aynı model |
| `mobile/student.onnx`, `mobile/student.json` | `student_v2.pt` modelinin ONNX hâli (MC Dropout açık) ve sınıf oranı düzeltmesinin ağırlıkları, telefon sayfası için |
| `checkpoints/prior.json` | Varsa uygulama ve telefon sayfası sınıf oranı düzeltmesini uygular (`class_prior.py` çıktısı) |

- Uygulama açılışta `student_v2.pt` ile başlar; kenar çubuğundan diğer modeller seçilerek karşılaştırılabilir. "MC geçişlerini tek batch'te çalıştır" seçeneği daha hızlıdır.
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
| `odak/model.py` | Siyam Fast-SCNN, önceden eğitilmiş Siyam ağlar (MobileNetV2, ConvNeXt-Tiny), McDropout, CORAL başlığı, parametre/GMAC sayımı |
| `odak/baselines.py` | Karşılaştırma için yayımlanmış iki küçük değişim tespiti ağı: FC-Siam-conc ve TinyCD |
| `odak/inference.py` | MC çıkarımı, belirsizlik, 256/128 çakışmalı karo, hız ölçümü |
| `odak/viz.py`, `odak/dil.py` | Hasar ve belirsizlik görselleri, önce denetlenecek binalar; arayüzün İngilizce metinleri |
| `odak/geo.py` | Afin dönüşüm, maskeden poligona geçiş, enkaz/yol tamponu, R oranı, rota |
| `odak/teacher.py` | BayeSiamMTL yeniden kurulumu (UNet + Bayesyen fark kod çözücü, MOPED/Flipout) |
| `odak/data.py` | xBD karo yükleyici (aşırı örnekleme, veri artırımı, KD etiketleri) ve OEM yükleyici |
| `odak/losses.py`, `odak/metrics.py` | CORAL/CE/KD kayıpları; piksel F1, ECE, NLL, resmî xView2 puanı |
| `odak/checkpoint.py`, `odak/train_utils.py` | Kontrol noktası biçimi ve ortak eğitim döngüsü |
| `prepare_xbd.py`, `sam2_masks.py` | Veri hazırlama ve SAM 2 maskeleri |
| `train_teacher.py`, `make_soft_labels.py`, `train.py` | Öğretmen, yumuşak etiketler, öğrenci |
| `evaluate.py`, `plots.py`, `run_all.sh` | Değerlendirme, makale grafikleri, tüm hat |
| `run_seed.py`, `run_v2.py` | Bir tohumun bütün deneyleri: 1. ve 2. tur |
| `colab/ikinci_tur.py` | 2. turun tamamı tek komutta: hazırlık, ayar seçimi, üç tohum, eski modeller, tablolar |
| `class_prior.py` | Doğal ve örneklenen sınıf oranları, düzeltme çarpanları |
| `decision_weights.py` | Resmî xView2 puanı için karar ağırlıkları; yalnızca doğrulama bölümünde seçilir |
| `evaluate_full.py`, `journal_stats.py`, `xview2_stats.py` | Tam test bölümünde ölçüm; tohum ortalaması, güven aralığı, eşleştirilmiş farklar; belirsizliğin hatalarla sınanması (AUROC, en belirsiz %20 binada bulunan hata payı); resmî xView2 puanı |
| `event_selfcheck.py` | Etiketsiz öz denetim: ortalama güvenin bir afetteki doğruluğu, ortalama olasılıkların hasar payını ne kadar iyi tahmin ettiği |
| `evaluate_buildings.py` | Bina bina sonuç tablosu (derece, alan, olasılıklar, belirsizlik): ek çözümlemeler için |
| `odak/field.py`, `field_reports.py` | Haritanın sahadan bildirilen birkaç binayla yeniden ayarlanması (altı sayı, yeniden eğitim yok) ve bunun görülmemiş afetlerde ölçümü |
| `make_paper.py`, `plot_journal.py`, `plot_roads.py` | Makaledeki sayılar, tablolar ve şekiller |
| `prepare_roads.py`, `evaluate_roads.py` | Gerçek yol kapanması verisi ve yol riski kuralının ölçümü |
| `compare_road_rules.py` | Kuralın, kapanmalardan öğrenen modellerle ve kısa yol dilimleriyle karşılaştırılması |
| `prepare_event.py`, `evaluate_event.py` | Eğitimde bulunmayan 2023 depremleri: görüntülerin hazırlanması, bina ve yol riski ölçümü |
| `make_event_examples.py` | 2023 depremlerinden uygulamanın örnek sahneleri: Kahramanmaraş ve Malatya, uzman dereceleri ve gerçekte kapanan yollarla |
| `prepare_folds.py`, `colab/kat.sh` | Daha çok afetle eğitim: EBD'nin afetlerinin yarısı eğitime katılır, öbür yarısında sınanır; sonra yarılar yer değiştirir |
| `colab/yeni_afet.sh` | Yeni afet denemelerinin tamamı: bina tabloları, uyarlama, daha çok afetle eğitim, karşılaştırma |
| `field_choice.py` | Sahada bakılacak binaların seçimi: rastgele, dereceye göre, belirsizliğe göre |
| `odak/adapt.py` | Yeni afete etiketsiz uyarlama (`evaluate_full.py`, `evaluate_buildings.py` ve `evaluate_event.py` için `--adapt 0.5`) |
| `fold_stats.py` | Son iki denemenin aynı afetlerde eşleştirilmiş karşılaştırması |
| `prepare_ebd.py`, `unseen_stats.py` | xBD'de bulunmayan 12 afet (EBD): verinin hazırlanması, afet bazında sonuçlar |
| `measure_speed.py`, `evaluate_passes.py` | Gecikme ölçümü; MC geçiş sayısının ve görünüm değiştirmenin etkisi |
| `plot_examples.py` | Örnek sahneler şekli (sahneler kurala göre seçilir, elle değil) |
| `export_onnx.py` | MC Dropout açık ONNX dışa aktarımı ve doğrulaması |
| `mobile/index.html` | Telefonda çalışan onnxruntime-web sayfası (Türkçe ve İngilizce) |

## Veri kaynakları ve lisanslar

- **xBD (xView2)**: https://xview2.org — CC BY-NC-SA 4.0. Palu ve Santa Rosa örnek sahneleri bu veri setindendir.
- **Copernicus EMS EMSR648** (bina hasarı ve kapalı yollar): © European Union, Copernicus Emergency Management Service.
- **OpenStreetMap** (yol ağı ve bina ayak izleri): © OpenStreetMap katkıcıları, ODbL.
- **Maxar Open Data Program** (2023 depremlerinin görüntüleri): © Maxar Technologies, CC BY-NC 4.0. Depoda yalnızca iki örnek sahnenin (Kahramanmaraş ve Malatya, 625 × 625 m) kesiti bulunur; görüntülerin tamamını `prepare_event.py` indirir.
- **EBD** (Wang vd., 2025; 12 afet, Maxar Open Data görüntüleri): https://doi.org/10.6084/m9.figshare.25285009. Veri depoda yer almaz, `prepare_ebd.py` indirir. Veri sayfasında lisans belirtilmediği için EBD ile eğitilen ağların (`prepare_folds.py`) ağırlıkları paylaşılmaz.
- **Eğitilmiş ağırlıklar** (`checkpoints/`, `mobile/student.onnx`): xBD ile eğitildi. xBD'nin koşullarına uygun olarak yalnızca ticari olmayan kullanım içindir.
