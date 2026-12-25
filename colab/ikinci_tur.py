"""İkinci turun tamamı, tek komut: eksik hazırlığı tamamlar, eğitim ayarını seçer, bütün modelleri eğitip tam test setinde
ölçer, birinci turun modellerini aynı kuralla yeniden sınar ve tabloları yazar. En sonda modeller, xBD'de bulunmayan 12 afetin
görüntülerinde (EBD, 14,5 GB, açık veri) uyarlanmadan sınanır; bu adım istenmezse --ebd-events none. Kesilirse aynı komut kaldığı yerden devam
eder, bitmiş işler atlanır. Önerilen modelin tohumları önce çalışır; ana sonuç böylece erken çıkar.

  python -u colab/ikinci_tur.py --store /content/drive/MyDrive/ODAK

Küçük ağ tek başına ekran kartını doldurmaz. 20 GB ve üstü belleği olan kartlarda (L4, A100) tohumlar bu yüzden yan yana
çalışır (--parallel 1/0 ile elle seçilir). Yan yana çalışırken düşen iş (ör. bellek yetmezse) sonda tek başına yinelenir.

İşi birden çok oturuma bölmek için: önce ayar seçimi bitmeli (<store>/recipe.json oluşur), sonra her oturum kendi tohumunu
çalıştırır (--seeds 22). Aynı tohum iki oturumda birden çalıştırılmamalı.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# Kalan modellerin sırası, tohuma göre kaydırılmış: ağır öğretmen eğitimleri aynı ana denk gelmesin.
# Damıtma (m2, m3) kendi tohumunun öğretmenini bekler.
SIRA = [["t2_convnext", "m2_kd", "m3_kd_coral", "m4_coral", "m0_scratch", "b1_fcsiam", "b2_tinycd", "f1_fast"],
        ["m4_coral", "m0_scratch", "t2_convnext", "m2_kd", "m3_kd_coral", "b1_fcsiam", "b2_tinycd", "f1_fast"],
        ["m4_coral", "t2_convnext", "m2_kd", "m3_kd_coral", "m0_scratch", "b1_fcsiam", "b2_tinycd", "f1_fast"]]


def kart_gb():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        return int(r.stdout.split()[0]) / 1024
    except (OSError, IndexError, ValueError):
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True, help="Kalıcı klasör (Drive)")
    ap.add_argument("--xbd", default="/content/xbd")
    ap.add_argument("--work", default="/content/work")
    ap.add_argument("--prep", default="/content/prep", help="3 sınıflı hazırlık (yalnızca eski modeller için)")
    ap.add_argument("--prep4", default="/content/prep4", help="4 dereceli hazırlık")
    ap.add_argument("--seeds", type=int, nargs="*", default=[11, 22, 33])
    ap.add_argument("--parallel", type=int, choices=[0, 1], default=None, help="Tohumları yan yana çalıştır (varsayılan: karta göre)")
    ap.add_argument("--ebd", default="/content/ebd", help="Görülmemiş afetler (prepare_ebd.py) için yerel klasör")
    ap.add_argument("--ebd-events", nargs="*", default=[], help="Yalnızca bu afetler; boşsa on ikisi, 'none' ise sınama yapılmaz")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="run_v2.py'ye aynen geçirilir (kod denemesi için)")
    a = ap.parse_args()
    targets, log = os.path.join(a.xbd, "test", "targets"), open(os.path.join(a.store, "gunluk_tur2.txt"), "a")
    t0, cpu, kilit = time.time(), os.cpu_count() or 2, threading.Lock()
    yan = bool(a.parallel) if a.parallel is not None else kart_gb() >= 20 and cpu >= 8
    env = {**os.environ, "OMP_NUM_THREADS": str(max(1, cpu // (len(a.seeds) + 1)))} if yan else None

    def yaz(s):
        with kilit:
            print(s, end="", flush=True)
            log.write(s)
            log.flush()

    def sh(*cmd, on="", zorunlu=True):
        p = subprocess.Popen([*map(str, cmd)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in p.stdout:
            yaz(on + line)
        if p.wait() and zorunlu:
            raise SystemExit("Hata: " + " ".join(map(str, cmd)) + "\nYukarıdaki son satırlara bakın; düzeltince aynı hücre kaldığı yerden devam eder.")
        return p.returncode == 0

    def v2(seed, *ek, **k):
        return sh(sys.executable, "-u", "run_v2.py", "--seed", seed, "--store", a.store, "--work", a.work, "--prep", a.prep, "--prep4", a.prep4,
                  "--targets", targets, *(["--workers", max(2, cpu // 3)] if yan else []), *ek, *a.extra, **k)

    def tablolar(baslik, son=False):
        yaz(f"\n##### {baslik} · {(time.time() - t0) / 3600:.1f} saat\n")
        r = os.path.join(a.store, "results_v2")
        sh(sys.executable, "-W", "ignore", "journal_stats.py", "--dir", r, zorunlu=False)
        sh(sys.executable, "-W", "ignore", "journal_stats.py", "--dir", r, "--karar", "ham", zorunlu=False)  # eğitim hedefleri düzeltmesiz karşılaştırılır (summary_ham.*)
        if son:  # duyarlılık: eğitim alanıyla örtüşen test karoları olmadan (summary_ortusmesiz.*)
            sh(sys.executable, "-W", "ignore", "journal_stats.py", "--dir", r, "--ortusmesiz", os.path.join(a.prep, "overlap.json"), zorunlu=False)
        sh(sys.executable, "-W", "ignore", "xview2_stats.py", "--dir", r, zorunlu=False)

    def gorulmemis(havuz=None):
        """Eğitilmiş modellerin xBD'de bulunmayan afetlerde, uyarlanmadan sınanması. Düşerse ana sonuçları etkilemez."""
        if a.ebd_events == ["none"]:
            return
        yaz(f"\n##### GÖRÜLMEMİŞ AFETLER · {(time.time() - t0) / 3600:.1f} saat\n")
        ek = ["--events", *a.ebd_events] if a.ebd_events else []
        if not sh(sys.executable, "-u", "prepare_ebd.py", "--out", a.ebd, *ek, *(["--no-download"] if os.path.exists(os.path.join(a.ebd, "yerel")) else []), zorunlu=False):
            yaz("Görülmemiş afetlerin verisi hazırlanamadı; bu adım atlandı. Aynı hücre yeniden çalıştırılınca yalnızca bu adım denenir.\n")
            return
        isler = [(s, "--unseen", a.ebd) for s in a.seeds] + ([(a.seeds[0], "--ensemble", *a.seeds, "--unseen", a.ebd)] if len(a.seeds) > 1 else [])
        if havuz:
            list(havuz.map(lambda j: v2(*j, on=f"[{'topluluk' if '--ensemble' in j else j[0]}] ", zorunlu=False), isler))
        for j in isler:  # yan yana düşen iş burada yinelenir; bitmişler atlanır
            v2(*j, zorunlu=False)
        sh(sys.executable, "-W", "ignore", "unseen_stats.py", "--dir", os.path.join(a.store, "results_v2_unseen"), zorunlu=False)

    # 1. Hazırlık: resmî test hedefleri, dört dereceli maskeler, sınıf oranları ve görüntü deposu
    eski = os.path.join(a.work, "cache")
    if os.path.isdir(eski) and shutil.disk_usage(a.work).free < 90e9:
        yaz("Yerel diskte yer açılıyor: birinci turun görüntü deposu siliniyor (gerekirse yeniden kurulur).\n")
        shutil.rmtree(eski, ignore_errors=True)
    n_label = len(glob.glob(os.path.join(a.xbd, "test", "labels", "*_post_disaster.json")))
    n_target = lambda: len(glob.glob(os.path.join(targets, "*_disaster_target.png"))) // 2  # öncesi ve sonrası
    if n_target() < n_label:
        tar = os.path.join(a.store, "veri", "test_images_labels_targets.tar")
        if not os.path.exists(tar):
            raise SystemExit(f"Resmî test hedefleri yok ve arşiv Drive'da bulunamadı: {tar}. 3. hücreyi çalıştırın.")
        yaz("Resmî test hedefleri çıkarılıyor…\n")
        sh("tar", "-xf", tar, "-C", a.xbd, "--wildcards", "*/targets/*")
    if n_label == 0 or n_target() != n_label:
        raise SystemExit(f"Test bölümü eksik: {n_label} etiket, {n_target()} hedef. 3. hücreyi çalıştırın.")
    for prep, k in ((a.prep, 3), (a.prep4, 4)):
        if not os.path.exists(os.path.join(prep, "overlap.json")):
            sh(sys.executable, "prepare_xbd.py", "--xbd", a.xbd, "--out", prep, "--train-splits", "train", "--val-mode", "region", "--classes", k)
    v2(11, "--only")
    yaz(f"Çalışma biçimi: {'tohumlar yan yana' if yan else 'sırayla'} · ekran kartı {kart_gb():.0f} GB · {cpu} işlemci çekirdeği · "
        f"yerel diskte {shutil.disk_usage(a.work).free / 1e9:.0f} GB boş\n")

    # 2. Sırayla: ayar seçimi, önerilen modelin tohumları, kalan modeller, birinci turun modelleri
    if not yan:
        v2(11, "--tune")
        for s in a.seeds:
            v2(s, "--only", "m1_ce")
        tablolar("ÖNERİLEN MODEL HAZIR")
        if len(a.seeds) > 1:
            v2(a.seeds[0], "--ensemble", *a.seeds)
        for s in a.seeds:
            v2(s)
        for s in a.seeds:
            v2(s, "--retest")
        tablolar("İKİNCİ TUR BİTTİ", son=True)
        gorulmemis()
        return

    # 2. Yan yana: aynı işler; birinci turun modelleri arka planda, ilk iki ayar denemesi ve tohumlar birlikte
    kalan, ana = [], set()

    def dene(on, seed, *ek):
        ok = v2(seed, *ek, on=f"[{on}] ", zorunlu=False)
        if not ok:
            yaz(f"[{on}] iş yarım kaldı, sonda yinelenecek: tohum {seed} {' '.join(ek)}\n")
            kalan.append((seed, ek))
        return ok

    def eskiler():
        for s in a.seeds:
            dene("eski", s, "--retest")

    def tohum(i, s):
        if dene(s, s, "--only", "m1_ce"):
            with kilit:
                ana.add(s)
                hepsi = len(ana) == len(a.seeds)
            if hepsi:
                tablolar("ÖNERİLEN MODEL HAZIR")
                if len(a.seeds) > 1:  # aynı 10 geçiş, tohumların ağlarına bölünerek
                    ex.submit(dene, "topluluk", a.seeds[0], "--ensemble", *map(str, a.seeds))
        dene(s, s, "--only", *SIRA[i % len(SIRA)])

    with ThreadPoolExecutor(len(a.seeds) + 2) as ex:  # tohumlar, eski modeller, topluluk
        arka = ex.submit(eskiler)
        if not os.path.exists(os.path.join(a.store, "recipe.json")):
            list(ex.map(lambda ad: v2(11, "--tune-only", ad, on=f"[{ad}] ", zorunlu=False), ("temel", "guclu")))  # düşerse --tune yineler
        v2(11, "--tune", on="[ayar] ")
        list(ex.map(lambda x: tohum(*x), enumerate(a.seeds)))
        arka.result()
        dene(a.seeds[0], a.seeds[0], "--only", "f2_teacher")  # Bayesyen öğretmen, bu turun ayarıyla: 3. aşamanın öğrenme oranını ilk tohum seçer
        list(ex.map(lambda s: dene(s, s, "--only", "f2_teacher"), a.seeds[1:]))
    for s, ek in kalan:
        v2(s, *ek)
    tablolar("İKİNCİ TUR BİTTİ", son=True)
    with ThreadPoolExecutor(len(a.seeds) + 1) as ex:
        gorulmemis(ex)


if __name__ == "__main__":
    main()
