"""Uygulamanın İngilizce metinleri. Anahtar, app.py'deki Türkçe metindir; sözlükte olmayan metin olduğu gibi kalır."""
EN = {
    # girdi
    "Görüntü kaynağı": "Image source", "Örnek sahne": "Example scene", "Kendi görüntüm": "My own images", "Sahne": "Scene",
    "`data/examples/` boş. xBD'den `*_pre_disaster.png`, `*_post_disaster.png` ve `*_post_disaster.json` dosyalarını oraya kopyalayın.":
        "`data/examples/` is empty. Copy `*_pre_disaster.png`, `*_post_disaster.png` and `*_post_disaster.json` files from xBD into it.",
    "Afet öncesi (pre)": "Before the disaster", "Afet sonrası (post)": "After the disaster", "xBD etiket JSON (harita için)": "xBD label JSON (for the map)",
    # kenar çubuğu
    "Hafif Siyam öğrenci model · MC Dropout · sınıf oranı düzeltmesi · OSM yol riski":
        "Lightweight Siamese student · MC Dropout · class-prior correction · OSM road risk",
    "Cihaz": "Device", "(kontrol noktası yok)": "(no checkpoint)", "Model ağırlığı (öğrenci / öğretmen)": "Model weights (student / teacher)",
    "Eğitilen best.pt dosyalarını checkpoints/ klasörüne anlamlı adlarla kopyalayın (ör. teacher.pt, s1_baseline.pt) ve buradan karşılaştırın.":
        "Copy trained best.pt files into checkpoints/ under meaningful names (e.g. teacher.pt, s1_baseline.pt) and compare them here.",
    "Öğretmen (BayeSiamMTL yeniden kurulumu, Bayesyen Flipout) · baş: {head}": "Teacher (BayeSiamMTL re-implementation, Bayesian Flipout) · head: {head}",
    "Öğrenci (Siyam {net}, MC Dropout) · baş: {head}": "Student (Siamese {net}, MC Dropout) · head: {head}",
    "MC geçiş sayısı (T)": "Number of MC passes (T)", "Her geçişte farklı görünüm": "Different view in every pass",
    "Karo her geçişte başka yöne döndürülür ya da aynalanır, sonuçlar ortalanır. Hesap yükü artmaz.":
        "In every pass the tile is rotated or mirrored differently and the results are averaged. The computational cost stays the same.",
    "Sınıf oranı düzeltmesi": "Class-prior correction",
    "Eğitimde hasarlı alanlar sık örneklendiği için model hasarı abartır; düzeltme bunu geri alır. Çapraz entropiyle eğitilen modeller içindir. "
    "Yeni bir afette saha bildirimi gelene kadar, binaların çoğunun hasarlı olduğu bölgelerde ya da yıkık binayı kaçırmanın yanlış alarmdan kötü olduğu durumlarda kapatın.":
        "Damaged areas were oversampled in training, so the model overstates damage; the correction undoes this. It is meant for models trained with "
        "cross-entropy. Switch it off for a new disaster until field reports arrive, where most buildings are damaged, or where missing a destroyed building is worse than a false alarm.",
    "MC geçişlerini tek batch'te çalıştır": "Run the MC passes in one batch",
    "Kapalı: T geçiş art arda. Açık: T kopya tek batch'te. Hangisinin hızlı olduğu cihaza bağlıdır.": "Off: T passes one after the other. On: T copies in one batch. Which one is faster depends on the device.",
    "Parametre": "Parameters", "Tek geçiş": "One pass", "{T} MC geçiş toplamı": "{T} MC passes in total",
    "Eğitilmiş ağırlık yok: model **rastgele ağırlıklarla** çalışıyor. Çıktılar anlamsızdır; yalnızca arayüz ve hız testi içindir.":
        "No trained weights: the model runs with **random weights**. Its output is meaningless and only serves to test the interface and the speed.",
    "① Karo Analizi": "① Damage analysis", "② Yol Risk Haritası": "② Road-risk map", "③ Deney Sonuçları": "③ Results", "④ Telefonda Çalıştır": "④ Run on a phone",
    # 1. sekme
    "Bina hasarı ve belirsizlik tahmini": "Building damage and its uncertainty",
    "Görüntü boyutları farklı: {a} ve {b}. Afet öncesi ve sonrası hizalı olmalı.": "The image sizes differ: {a} and {b}. The two images must be aligned.",
    "Belirsizlik haritası": "Uncertainty map", "Karşılıklı bilgi (epistemik)": "Mutual information (epistemic)", "Tahmin entropisi (toplam)": "Predictive entropy (total)",
    "Katman saydamlığı": "Layer opacity", "Boyut: {w}×{h} · karo 256, kaydırma 128": "Size: {w}×{h} · tile 256, stride 128", "▶ Analiz et": "▶ Analyse",
    "Karolar işleniyor… %{p:.0f}": "Processing tiles… {p:.0f}%", "Afet öncesi": "Before the disaster", "Afet sonrası": "After the disaster",
    "Hasar haritası (yeşil hasarsız · turuncu hasarlı · kırmızı yıkık · beyaz çerçeve: önce denetlenecek)":
        "Damage map (green intact · orange damaged · red destroyed · white outline: check first)",
    "{ad} (açık renk = belirsiz)": "{ad} (bright = uncertain)", "Karo sayısı": "Tiles", "Karo başına ({T} MC)": "Per tile ({T} MC)",
    "Karo/saniye (MC dâhil)": "Tiles per second (with MC)", "%{v:.1f}": "{v:.1f}%", "%{v:.0f}": "{v:.0f}%",
    "Tahmini doğruluk": "Estimated accuracy", "Hasarlı / yıkık bina alanı": "Damaged / destroyed area",
    "Tüm binaların hasarlı ve yıkık olma olasılıklarının ortalaması.": "The mean probability of being damaged or destroyed over all buildings.",
    "Modelin kendi kararlarının doğru olma olasılığı, bina pikselleri üzerinde ortalanır; hasar etiketi gerekmez. Önerilen modelde, "
    "sınıf oranı düzeltmesi açıkken, xBD'nin test afetlerinde gerçek doğruluktan ortalama 2 puan ayrılmıştır. Modelin hiç görmediği 12 afette ise "
    "ayrılık ortalama 12 puandır: yeni bir afette bu sayıya güvenmeyin, aşağıya sahadan birkaç bina bilgisi girin. Öğretmende güvenilir değildir.":
        "The probability that the model's own decisions are correct, averaged over the building pixels; no damage labels are needed. For the proposed model with "
        "the class-prior correction switched on, it differed from the true accuracy by 2 points on average in the test disasters of xBD, but by 12 points in 12 disasters "
        "that the model had never seen. Do not rely on it after a new disaster; enter a few field reports below. It is not reliable for the teacher.",
    "Kahramanmaraş depremi, 2023 (modelin hiç görmediği afet)": "Kahramanmaraş earthquake, 2023 (disaster never seen by the model)",
    "Malatya, 2023 depremleri (karlı ve eğik görüntü; model burada başarısız)": "Malatya, 2023 earthquakes (snow and oblique view; the model fails here)",
    "Palu depremi ve tsunamisi, 2018": "Palu earthquake and tsunami, 2018", "Santa Rosa yangını, 2017": "Santa Rosa wildfire, 2017",
    "Bilinmiyor": "Unknown", "Hasarsız": "Intact", "Hasarlı": "Damaged", "Yıkık": "Destroyed",
    "Bu görüntüde saha bilgisi için yeterli bina yok.": "There are too few buildings in this image for field reports.",
    "Aşağıdaki binalar **rastgele** seçildi. Sahada ne durumda olduklarını girin; harita bu bilgiyle yeniden ayarlanır, model yeniden eğitilmez.":
        "The buildings below were chosen **at random**. Enter their condition on the ground; the map is recalibrated with these reports, and the model is not trained again.",
    "Makaledeki sınama: 25 bina bilgisi, modelin hiç görmediği 12 afette doğru derecelendirilen bina payını %{a:.0f}'den %{b:.0f}'e çıkardı, "
    "modelin kendi tahminindeki hatayı {c:.0f} puandan {d:.0f} puana indirdi.":
        "Test in the paper: in 12 disasters that the model had never seen, 25 reports raised the share of correctly graded buildings from {a:.0f}% to {b:.0f}% "
        "and cut the error of the model's own estimate from {c:.0f} to {d:.0f} points.",
    "Sorulan bina sayısı": "Number of buildings", "Etiketten doldur (deneme)": "Fill in from the labels (trial)",
    "Bu sahnenin uzman etiketi var; saha bilgisi yerine etiketteki dereceler kullanılır.": "This scene has expert labels; their grades are used in place of field reports.",
    "Sahada bakılacak binalar": "Buildings to inspect on the ground", "Bina no": "Building no.", "Haritada": "On the map", "Sahada": "On the ground",
    "Düzeltme için en az 5 binanın durumunu girin.": "Enter the condition of at least 5 buildings to correct the map.",
    "Önce: yalnızca modelin haritası": "Before: map of the model alone", "Sonra: {n} bina bilgisiyle": "After: with {n} reports",
    "Gerçek doğruluk ({n} bina)": "True accuracy ({n} buildings)", "önce {v}": "before: {v}",
    "Sorulmayan etiketli binalarda ölçülür. Tek sahnede bina az olduğu için bu sayı oynaktır.":
        "Measured on the labelled buildings that were not asked for. One scene has few buildings, so this value varies a lot.",
    "Aynı sahnenin yol risk haritası (②) da bu düzeltmeyle çizilebilir.": "The road-risk map (②) of the same scene can also be drawn with this correction.",
    "📋 Sahadan bilgi gir: birkaç binayla haritayı düzelt": "📋 Enter field reports: correct the map with a few buildings",
    "Sahadan gelen {n} bina bilgisiyle düzeltilmiş hasar haritasını kullan": "Use the damage map corrected with the {n} field reports",
    "Bu sahnede uzmanlar deprem sonrası **{n} yol parçasını** kapalı işaretledi (haritada siyah kesikli çizgi). "
    "Yüksek riskli yollar bunların **{k}** tanesiyle örtüşüyor.":
        "In this scene, experts marked **{n} road segments** as closed after the earthquake (dashed black lines on the map). "
        "The high-risk roads overlap with **{k}** of them.",
    "Gerçekte kapanan yollar": "Roads that were really closed", "Gerçekte kapanan yol": "Road that was really closed",
    "Bu haritaya temkinli yaklaşın: model, bina kararlarının yalnızca yaklaşık %{v:.0f}'inin doğru olduğunu tahmin ediyor. "
    "Kar, bulut, gölge ya da eğik çekim buna yol açabilir. Kararları sahadan doğrulayın.":
        "Treat this map with caution: the model estimates that only about {v:.0f}% of its building decisions are correct. "
        "Snow, clouds, shadows or an oblique view can cause this. Verify the decisions on the ground.",
    "Önce denetlenecek bina": "Buildings to check first",
    "Derecesi en belirsiz %20 bina. Uzman denetimine bunlardan başlanırsa yanlışların çoğu az emekle bulunur.":
        "The 20% of the buildings with the most uncertain grade. An expert who starts with them finds most of the errors with little effort.",
    "Hız, ilk karodaki ısınma etkisini dışlamak için karo sürelerinin medyanıdır. Cihaz: {d}": "Speed is the median over the tiles, which excludes the warm-up of the first one. Device: {d}",
    # 2. sekme
    "Enkaz kaynaklı yol risk haritası ve güvenli rota": "Road risk from debris and a safe route",
    "R = (Yol ∩ Enkaz yayılımı) / Yol × 100 · R bir **risk göstergesidir**, yolun fiziksel olarak kapandığının kanıtı değildir.":
        "R = (road ∩ debris) / road × 100 · R is a **risk indicator**, not evidence that the road is physically blocked.",
    "Harita için xBD etiket JSON'u gerekir (piksel → coğrafi koordinat dönüşümü buradan kestirilir).":
        "The map needs the xBD label JSON (the transform from pixels to coordinates is estimated from it).",
    "Bina kaynağı": "Buildings from", "Model tahmini": "Model prediction", "Etiket (yer gerçeği)": "Label (ground truth)",
    "Yer gerçeği seçeneği, yol risk modülünü bina tahmininden bağımsız test etmek içindir.": "The ground-truth option tests the road-risk module independently of the damage prediction.",
    "Hasarlı tamponu (m)": "Buffer, damaged (m)", "Yıkık tamponu (m)": "Buffer, destroyed (m)",
    "Varsayılanlar 2023 depremlerindeki gerçek kapalı yollarla ayarlandı.": "The defaults were calibrated on real road closures of the 2023 earthquakes.",
    "Kırmızı eşiği R (%)": "Red threshold R (%)", "▶ Haritayı oluştur": "▶ Build the map", "Hasar tahmini… %{p:.0f}": "Predicting damage… {p:.0f}%",
    "OSM yol ağı alınıyor (önbellekte yoksa internet gerekir)…": "Loading the OSM road network (needs internet unless cached)…",
    "Harita oluşturulamadı: {e}": "The map could not be built: {e}", "Bina": "Buildings", "Hasarlı / yıkık": "Damaged / destroyed",
    "Yüksek riskli yol": "High-risk roads", "Orta riskli yol": "Medium-risk roads", "Yol segmenti": "Road segments", "Uydu (Esri)": "Satellite (Esri)",
    "Afet sonrası görüntü": "Post-disaster image", "Enkaz yayılımı": "Debris", "Binalar": "Buildings", "Yol riski": "Road risk", "Yol": "Road",
    "Yüksek": "High", "Orta": "Medium", "Düşük": "Low", "Başlangıç": "Start", "Hedef": "Destination", "Normal en kısa rota": "Shortest route",
    "Güvenli rota (kırmızı yollardan kaçınır)": "Safe route (avoids red roads)",
    "Haritaya **iki kez tıklayın**: 1. tık başlangıç, 2. tık hedef. Güvenli rota, Yüksek riskli yollara 20 kat maliyet vererek Dijkstra ile hesaplanır; "
    "başka yol yoksa riskli yoldan geçtiğini belirtir.":
        "**Click the map twice**: first the start, then the destination. The safe route is computed with Dijkstra's algorithm; high-risk roads cost 20 times "
        "their length. If there is no other way, the route says that it uses a risky road.",
    "Noktaları sıfırla": "Reset points", "Normal rota: **{m:.0f} m**, {n} yüksek riskli segment": "Shortest route: **{m:.0f} m**, {n} high-risk segments",
    "Güvenli rota: **{m:.0f} m**, {n} yüksek riskli segment": "Safe route: **{m:.0f} m**, {n} high-risk segments", " (kaçınılamadı)": " (unavoidable)",
    "İki nokta arasında **yol bulunamadı**.": "**No route found** between the two points.", "Yol segmentleri tablosu (R değerleri)": "Table of road segments (R values)",
    "GeoJSON indir": "Download GeoJSON",
    # 3. sekme
    "Karşılaştırma, ablasyon ve hız": "Comparison, ablation and speed",
    "**Resmî xBD test bölümünün tamamı** ({n} görüntü çifti, on afet, {t} tohum; ortalama ve %95 güven aralığı)":
        "**Complete official xBD test split** ({n} image pairs, ten disasters, {t} seeds; mean and 95% confidence interval)",
    "Ağırlıklı F1": "Weighted F1", "Makro F1": "Macro F1", "Bina F1": "Building F1", "Sınıf bazlı ECE": "Class-wise ECE", "xView2 puanı (4 sınıf)": "xView2 score (4 classes)",
    "Ders aşamasının sonuçları: beş afet, 80 test görüntüsü (tam test bölümüyle karşılaştırılamaz)":
        "Results of the course phase: five disasters, 80 test images (not comparable with the complete test split)",
    "Metrik": "Metric", "Makalenin sonucu (Hertel vd., 2025)": "Paper (Hertel et al., 2025)", "Bizim tekrarladığımız sonuç": "Our re-implementation", "Geliştirilmiş yöntem": "Improved method",
    "**Karşılaştırma tablosu**": "**Comparison**", "**Ablasyon (xBD test seti)**": "**Ablation (xBD test set)**", "Koşul": "Run", "F1 (ağırlıklı)": "F1 (weighted)", "F1 (makro)": "F1 (macro)",
    "**Hız (256×256 karo, batch=1)**": "**Speed (256×256 tile, batch=1)**", "**Bu cihazda hız ölçümü**": "**Speed on this device**", "Tekrar": "Repetitions", "⏱ Ölç": "⏱ Measure",
    "Ölçülüyor…": "Measuring…", "Mod": "Mode", " (ardışık)": " (sequential)", "ms (medyan)": "ms (median)", "Cihaz adı (kaydetmek için)": "Device name (for saving)",
    "results.json'a kaydet": "Save to results.json", "Kaydedildi.": "Saved.",
    # 4. sekme
    "Telefonu uç cihaz olarak kullanma": "Using a phone as the edge device", "**A) Saha ekibi arayüzü** — bu uygulamayı telefondan açın": "**A) Interface for field teams**: open this app on a phone",
    "Telefon ve bilgisayar aynı Wi-Fi'da olmalı. Sınıf ağı engellerse bilgisayarı telefonun hotspot'una bağlayın. Uygulama `--server.address 0.0.0.0` ile başlatılmalı.":
        "Phone and computer must share a Wi-Fi network. If the network blocks this, connect the computer to the phone's hotspot. Start the app with `--server.address 0.0.0.0`.",
    "**B) Model telefonun kendi işlemcisinde** — onnxruntime-web": "**B) The model on the phone's own processor**: onnxruntime-web",
    "`mobile/student.onnx` hazır ({mb:.1f} MB).": "`mobile/student.onnx` is ready ({mb:.1f} MB).", "`mobile/student.onnx` yok. Önce: `python export_onnx.py`": "`mobile/student.onnx` is missing. First run: `python export_onnx.py`",
    "Telefon sayfasının sunucusu:": "Server for the phone page:",
    "Telefondaki sayfa, T MC geçişini telefonun kendi işlemcisinde çalıştırıp ms/FPS değerini gösterir.": "The page runs the T MC passes on the phone's own processor and shows the time per tile.",
}
