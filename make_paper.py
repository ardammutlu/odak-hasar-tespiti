"""Makale tabloları ve metindeki sayılar: sonuç dosyalarından LaTeX üretir (iki dil). Elle sayı yazılmaz.

  python make_paper.py --dir results_v2 --out ../odak_dergi --lang tr
Okur : <dir>/summary.json (journal_stats.py), <dir>/seed*/*.npz; varsa <dir>/xview2.json (xview2_stats.py), unseen.json (unseen_stats.py) ve --prior
Yazar: <out>/sayilar_<dil>.tex (makrolar), <out>/tablo_*_<dil>.tex (tablo gövdeleri)
Makro adları: \\<Model><Olcut>[Sd|Ci], ör. \\BaseFw = 59,7 · \\BaseFwSd · \\BaseFwCi; farklar \\d<A><B><Olcut>[Ci];
sınıf oranı düzeltmesi: \\h<Model><Olcut> (ham), \\k<Model><Olcut>[Ci] (düzeltilmiş − ham); resmî xView2 puanı: \\XvScore, \\XvLoc, \\XvDmg …
Sonucu henüz olmayan modellerin makroları \\bekle'dir; ana metinde \\newcommand{\\bekle}{...} tanımlanmalıdır.
"""
import argparse
import glob
import json
import os

import numpy as np

MOD = {"teacher": "Tch", "f2_teacher": "Tchn", "s1_baseline": "Base", "s2_kd_ce": "Kd", "s4_coral": "Cor", "s3_kd_coral": "KdCor", "f1_fast": "Basen",
       "b1_fcsiam": "Fcs", "b2_tinycd": "Tcd", "m0_scratch": "Mscr",
       "m1_ce": "M", "m1_ens": "Ens", "m2_kd": "Mkd", "m4_coral": "Mcor", "m3_kd_coral": "Mkdcor", "t2_convnext": "Conv"}
MET = {"f1w": "Fw", "f1m": "Fm", "f1_no": "Fn", "f1_dmg": "Fd", "f1_des": "Fy", "f1_loc": "Loc", "f1w_b": "Fwb",
       "f1m_b": "Fmb", "ece": "Ece", "cwece": "Cw", "nll": "Nll"}
KAL = ("ece", "cwece", "nll")  # küçük olan iyi, üç ondalık
# belirsizliğin hataları göstermesi (journal_stats.py, "unc") -> \\u<Model><Ad>[Ci]
UNC = {"auc_H": "Auc", "auc_MI": "AucMi", "bina_auc_H": "BAuc", "bina_hata": "BHata", "bina_bul20_H": "BBul", "bina_bul20_MI": "BBulMi",
       "bina_kalan20": "BKalan", "auc_tam": "ATam"}
UNCS = ["teacher", "f2_teacher", "s1_baseline", "f1_fast", "b1_fcsiam", "b2_tinycd", "m0_scratch", "m1_ce", "m1_ens", "m2_kd", "m4_coral", "m3_kd_coral", "t2_convnext"]  # tablonun satırları
# parametre (M) ve geçiş başına GMAC, 256x256 (odak/model.py count_params, count_gmacs)
BOY = {"teacher": (4.05, 6.05), "f2_teacher": (4.05, 6.05), "f1_fast": (1.24, .43), "s1_baseline": (1.24, .43), "s2_kd_ce": (1.24, .43), "s4_coral": (1.24, .43), "s3_kd_coral": (1.24, .43),
       "b1_fcsiam": (1.55, 4.15), "b2_tinycd": (.29, .83),
       "m0_scratch": (.68, .43), "m1_ce": (.68, .43), "m1_ens": (2.05, .43), "m2_kd": (.68, .43), "m4_coral": (.68, .43), "m3_kd_coral": (.68, .43),
       "t2_convnext": (30.19, 6.80)}
AFET = ["f2_teacher", "f1_fast", "b2_tinycd", "m1_ce", "t2_convnext"]  # afet tablosunun sütunları: hepsi ortak ayarla eğitildi
NAME = {"tr": {"teacher": r"BayeSiamMTL ($T{=}100$)", "f2_teacher": r"BayeSiamMTL, ortak ayar", "f1_fast": "Fast-SCNN, ortak ayar", "s1_baseline": "Fast-SCNN (CE)", "s2_kd_ce": "Fast-SCNN + KD",
               "s4_coral": "Fast-SCNN + CORAL", "s3_kd_coral": "Fast-SCNN + KD + CORAL",
               "b1_fcsiam": "FC-Siam-conc", "b2_tinycd": "TinyCD", "m0_scratch": "Önerilen, ön eğitimsiz",
               "m1_ce": "Önerilen (CE)", "m1_ens": "Önerilen, 3 ağ", "m2_kd": "Önerilen + KD", "m4_coral": "Önerilen + CORAL",
               "m3_kd_coral": "Önerilen + KD + CORAL", "t2_convnext": "ConvNeXt-Tiny (öğretmen)"},
        "en": {"teacher": r"BayeSiamMTL ($T{=}100$)", "f2_teacher": r"BayeSiamMTL, com.\ recipe", "f1_fast": "Fast-SCNN, common recipe", "s1_baseline": "Fast-SCNN (CE)", "s2_kd_ce": "Fast-SCNN + KD",
               "s4_coral": "Fast-SCNN + CORAL", "s3_kd_coral": "Fast-SCNN + KD + CORAL",
               "b1_fcsiam": "FC-Siam-conc", "b2_tinycd": "TinyCD", "m0_scratch": "Proposed, from scratch",
               "m1_ce": "Proposed (CE)", "m1_ens": "Proposed, 3 networks", "m2_kd": "Proposed + KD", "m4_coral": "Proposed + CORAL",
               "m3_kd_coral": "Proposed + KD + CORAL", "t2_convnext": "ConvNeXt-Tiny (teacher)"}}
DIS = {"guatemala-volcano": ("Guatemala, yanardağ", "Guatemala, volcano"), "hurricane-florence": ("Florence, kasırga", "Florence, hurricane"),
       "hurricane-harvey": ("Harvey, kasırga", "Harvey, hurricane"), "hurricane-matthew": ("Matthew, kasırga", "Matthew, hurricane"),
       "hurricane-michael": ("Michael, kasırga", "Michael, hurricane"), "mexico-earthquake": ("Meksika, deprem", "Mexico, earthquake"),
       "midwest-flooding": ("Midwest, sel", "Midwest, flooding"), "palu-tsunami": ("Palu, deprem ve tsunami", "Palu, earthquake and tsunami"),
       "santa-rosa-wildfire": ("Santa Rosa, yangın", "Santa Rosa, wildfire"), "socal-fire": ("Güney Kaliforniya, yangın", "Southern California, wildfire")}
# resmi eğitim bölümünden eğitim / doğrulama görüntü sayıları (prepare_xbd.py --val-mode region --seed 11 çıktısı)
N_IMG = {"guatemala-volcano": (17, 1), "hurricane-florence": (288, 31), "hurricane-harvey": (288, 31), "hurricane-matthew": (215, 23),
         "hurricane-michael": (309, 34), "mexico-earthquake": (109, 12), "midwest-flooding": (252, 27), "palu-tsunami": (102, 11),
         "santa-rosa-wildfire": (204, 22), "socal-fire": (741, 82)}
# xBD'de bulunmayan afetler (EBD)
EBD = {"earthquake-turkey": ("Türkiye, deprem", "Türkiye, earthquake"), "hurricane-ian": ("Ian, kasırga", "Ian, hurricane"),
       "hurricane-ida": ("Ida, kasırga", "Ida, hurricane"), "hurricane-laura": ("Laura, kasırga", "Laura, hurricane"),
       "hurricane-delta": ("Delta, kasırga", "Delta, hurricane"), "hurricane-irma": ("Irma, kasırga", "Irma, hurricane"),
       "hurricane-dorian": ("Dorian, kasırga", "Dorian, hurricane"), "pakistan-flooding": ("Pakistan, sel", "Pakistan, flooding"),
       "texas-tornadoes": ("Teksas, hortum", "Texas, tornadoes"), "mount-semeru-eruption": ("Semeru, yanardağ", "Semeru, volcano"),
       "stvincent-volcano": ("St. Vincent, yanardağ", "St Vincent, volcano"), "tonga-volcano": ("Tonga, yanardağ", "Tonga, volcano")}
GY = {"s1_baseline": "Base", "b1_fcsiam": "Fcs", "b2_tinycd": "Tcd", "m1_ce": "M", "t2_convnext": "Conv", "m1_ens": "Ens"}
XV = {"score": "Score", "loc": "Loc", "damage": "Dmg", "no": "No", "minor": "Minor", "major": "Major", "destroyed": "Des"}
PAIRS = [("s1_baseline", "teacher"), ("s2_kd_ce", "s1_baseline"), ("s4_coral", "s1_baseline"), ("s3_kd_coral", "s1_baseline"),  # ilk adım
         ("f1_fast", "s1_baseline"), ("m0_scratch", "f1_fast"), ("m1_ce", "m0_scratch"), ("m1_ce", "s1_baseline"),  # ayar + mimari + ön eğitim = toplam
         ("f2_teacher", "teacher"), ("m1_ce", "teacher"), ("m1_ce", "f2_teacher"),
         ("m1_ce", "f1_fast"), ("m1_ce", "b1_fcsiam"), ("m1_ce", "b2_tinycd"), ("t2_convnext", "m1_ce"),
         ("m1_ens", "m1_ce"), ("m2_kd", "m1_ce"), ("m4_coral", "m1_ce"), ("m3_kd_coral", "m1_ce")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", choices=["tr", "en"], default="tr")
    ap.add_argument("--prior", default=None, help="class_prior.py çıktısı (sınıf payları metne makro olarak girer)")
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.dir, "summary.json")))
    M, D, P, tr = S["models"], S.get("duzeltme", {}), S["pairs"], a.lang == "tr"
    BEK = r"\bekle"
    nd = lambda k: 3 if k in KAL else 1
    f = lambda v, n, sign=False: (f"{v:.{n}f}" if not sign or not round(v, n) else f"{v:+.{n}f}").replace("-0." + "0" * n, "0." + "0" * n).replace("-", "$-$").replace("+", "$+$").replace(".", "{,}" if tr else ".")
    ci = lambda c, n, sign=False: (f"{f(c[0], n, True)} {'ile' if tr else 'to'} {f(c[1], n, True)}" if sign else f"{f(c[0], n)}--{f(c[1], n)}")
    out = [f"% make_paper.py ile üretildi; elle değiştirmeyin. Tohumlar: {', '.join(S['seeds'])}"]
    mac = lambda n, v: out.append(f"\\newcommand{{\\{n}}}{{{v}}}")
    tek = {m for m, v in M.items() if len(v["f1w"]["seeds"]) == 1 and m != "m1_ens"}  # journal_stats.py --az: tek eğitimi olan model
    ogr = "f2_teacher" in tek
    mac("tekNot", ("; $\\ddagger$: tek eğitim" if tr else "; $\\ddagger$: one seed") if tek else "")  # tablo başlıklarına
    mac("tekEs", (", öbür modelin aynı tohumuyla karşılaştırılmıştır" if tr else ", compared with the same seed of the other model") if tek else "")
    mac("tekSinir", (" Öğretmen, öğrencinin ayarıyla yalnızca bir kez eğitilmiştir." if tr else " With the recipe of the student, the teacher was trained only once.") if ogr else "")
    mac("tekOgr", "$^\\ddagger$" if ogr else ""); mac("tekMetin", (" (tek eğitim)" if tr else " (one seed)") if ogr else "")
    mac("tekTohum", ("; ortak ayarla eğitilen Bayesyen öğretmen ise bir kez eğitilmiştir" if tr else ", except the Bayesian teacher with the common recipe, which was trained once") if ogr else "")
    n = len(S["seeds"]); mac("nTohum", dict(enumerate(("bir", "iki", "üç", "dört", "beş") if tr else ("one", "two", "three", "four", "five"), 1)).get(n, n)); mac("nTest", S["n_images"]); mac("nBolge", S["n_regions"])

    # Model ölçütleri, farklar ve sınıf oranı düzeltmesinin etkisi; sonucu olmayan her şey \\bekle
    for m, ad in MOD.items():
        for k, s in MET.items():
            q = M.get(m, {}).get(k)
            mac(ad + s, f(q["mean"], nd(k)) if q else BEK)
            mac(ad + s + "Sd", BEK if not q else f(q["std"], nd(k)) if q["std"] is not None else "--")
            mac(ad + s + "Ci", ci(q["ci95"], nd(k)) if q else BEK)
            q = D.get(m, {}).get(k)
            mac(f"h{ad}{s}", f(q["ham"], nd(k)) if q else BEK)
            mac(f"k{ad}{s}", f(q["diff"], nd(k), True) if q else BEK)
            mac(f"k{ad}{s}Ci", ci(q["ci95"], nd(k), True) if q else BEK)
    for x, y in PAIRS:
        for k in ("f1w", "f1m", *KAL):
            v = P.get(f"{x}-{y}|{k}")
            mac(f"d{MOD[x]}{MOD[y]}{MET[k]}", f(v["diff"], nd(k), True) if v else BEK)
            mac(f"d{MOD[x]}{MOD[y]}{MET[k]}Ci", ci(v["ci95"], nd(k), True) if v else BEK)
    # Eğitim hedefleri düzeltmesiz de karşılaştırılır (journal_stats.py --karar ham -> summary_ham.json)
    p = os.path.join(a.dir, "summary_ham.json")
    PH = json.load(open(p))["pairs"] if os.path.exists(p) else {}
    for x, y in PAIRS:
        for k in ("f1w", "f1m"):
            v = PH.get(f"{x}-{y}|{k}")
            mac(f"hd{MOD[x]}{MOD[y]}{MET[k]}", f(v["diff"], 1, True) if v else BEK)
            mac(f"hd{MOD[x]}{MOD[y]}{MET[k]}Ci", ci(v["ci95"], 1, True) if v else BEK)

    U = S.get("unc", {})
    for m, ad in MOD.items():
        for k, s in UNC.items():
            q = U.get(m, {}).get(k)
            mac(f"u{ad}{s}", f(q["mean"], 1) if q else BEK)
            mac(f"u{ad}{s}Ci", ci(q["ci95"], 1) if q else BEK)

    q = [v for m in ("m2_kd", "m4_coral", "m3_kd_coral") if m in M and m in D for v in (M[m]["f1w"]["mean"], D[m]["f1w"]["ham"])]
    mac("mKdEnFw", f(max(q), 1) if len(q) == 6 else BEK)  # damıtma ya da CORAL ile eğitilen önerilen öğrencilerin en iyisi, düzeltmeli ya da düzeltmesiz
    # Resmî xView2 puanı
    p = os.path.join(a.dir, "xview2.json")
    X4 = json.load(open(p))["models"] if os.path.exists(p) else {}
    for m, ad in MOD.items():  # dört dereceyle eğitilen bütün modellerin puanı
        q = X4.get(m, {}).get("x2_dec", {})
        mac("Xs" + ad, f(q["score"]["mean"], 1) if q else BEK); mac("Xd" + ad, f(q["damage"]["mean"], 1) if q else BEK)
    X = X4.get("m1_ce", {})
    for m, h in (("t2_convnext", "Xt"), ("b1_fcsiam", "Xf"), ("b2_tinycd", "Xc"), ("f2_teacher", "Xb")):  # tablodaki öteki satırlar
        for k, s in XV.items():
            q = X4.get(m, {}).get("x2_dec", {}).get(k)
            mac(h + s, f(q["mean"], 1) if q else BEK)
    for k, s in XV.items():
        q = X.get("x2_dec", {}).get(k)  # karar ağırlıkları doğrulamada seçilmiş
        mac("Xv" + s, f(q["mean"], 1) if q else BEK)
        mac("Xv" + s + "Sd", f(q["std"], 1) if q and q["std"] is not None else BEK)
        mac("Xv" + s + "Ci", ci(q["ci95"], 1) if q else BEK)
        mac("hXv" + s, f(X["x2"][k]["mean"], 1) if q else BEK)      # ham karar
        mac("oXv" + s, f(X["x2_adj"][k]["mean"], 1) if q else BEK)  # sınıf oranı düzeltmesi
    for m, h in (("m1_ce", "Xv"), ("t2_convnext", "Xt")):  # ikinci sayım: hasar bütün bina piksellerinde (MambaBDA'nın açık kodundaki gibi)
        for k, s in XV.items():
            q = X4.get(m, {}).get("x2t_dec", {}).get(k)
            mac(h + "T" + s, f(q["mean"], 1) if q else BEK)
        q = X4.get(m, {}).get("x2t_dec", {}).get("score")
        mac(h + "TScoreCi", ci(q["ci95"], 1) if q else BEK)
        mac("mbaF" + ("" if m == "m1_ce" else "C"), f(80.97 - q["mean"], 1) if q else BEK)  # MambaBDA-Tiny ile fark, aynı sayımla (Chen vd., Tablo IX)
        q = X4.get(m, {}).get("x2n_dec_fark")  # her binaya tek derece vermenin resmî puana etkisi
        mac(h + "ObjF", f(q["diff"], 1, True) if q else BEK)
        mac(h + "ObjFCi", ci(q["ci95"], 1, True) if q else BEK)
    q = X.get("x2_dec_fark")
    mac("kXvScore", f(q["diff"], 1, True) if q else BEK)
    mac("kXvScoreCi", ci(q["ci95"], 1, True) if q else BEK)
    # Hasarlı bina payı en yüksek olay: düzeltmenin varsayımı burada bozulur
    q = S["per_disaster"]["hurricane-matthew"]
    for m, ad in MOD.items():
        mac("Mat" + ad, f(q[m], 1) if m in q and D else BEK)
        mac("hMat" + ad, f(q["ham"][m], 1) if m in q.get("ham", {}) else BEK)
    if a.prior:
        q = json.load(open(a.prior))
        uc = lambda v: v if len(v) == 3 else [v[0], v[1] + v[2], v[3]]  # dört derece -> üç sınıf
        for r, u, v in zip("NDY", uc(q["natural"]), uc(q["sampled"])):
            mac("onDogal" + r, f(100 * u, 1)); mac("onOrnek" + r, f(100 * v, 1))
        kat = (uc(q["natural"])[0] / uc(q["sampled"])[0]) / (uc(q["natural"])[1] / uc(q["sampled"])[1])  # düzeltmeden sonra Hasarlı'nın Hasarsız'ı geçmesi için gereken oran
        mac("esKat", f(kat, 1)); mac("esP", f"{100 * kat / (1 + kat):.0f}")
    # Düzeltilmemiş çıktının ortalama güveni ve Hasarlı olasılığı yüksek bina pikselleri: düzeltme yassı olasılıklara uymaz.
    # Olasılıklar 1/15 genişliğindeki kutularda sayılıdır; gereken düzey (%77) 11/15 ile 12/15 arasındadır.
    for m, ad in MOD.items():
        Z = [z for z in (np.load(p) for p in sorted(glob.glob(os.path.join(a.dir, "seed*", m + ".npz")))) if z["done"].all()] if m in M else []
        g, h = (sum(z["bins"].sum(0) for z in Z), sum(z["bins_k"].sum(0)[1] for z in Z)) if Z else (0, 0)
        mac("gv" + ad, f(100 * g[:, 1].sum() / g[:, 0].sum(), 1) if Z else BEK)
        mac("pd" + ad, f(100 * h[11:, 0].sum() / h[:, 0].sum(), 1) if Z else BEK)  # > 11/15: gereken düzeyi (\\esP) geçenler için üst sınır
        mac("pdu" + ad, f(100 * h[12:, 0].sum() / h[:, 0].sum(), 1) if Z else BEK)  # > 12/15 (%80): alt sınır

    # Yerel ölçümler: hız (measure_speed.py), geçiş sayısı (evaluate_passes.py), görülmemiş olay (evaluate_event.py)
    def oku(n):
        p = os.path.join(a.dir, n)
        return json.load(open(p)) if os.path.exists(p) else {}
    O = oku("summary_ortusmesiz.json").get("models", {}).get("m1_ce", {})  # eğitim alanıyla örtüşen test karoları çıkarılınca
    mac("ortFw", f(O["f1w"]["mean"], 1) if O else BEK); mac("ortFm", f(O["f1m"]["mean"], 1) if O else BEK)
    H = oku("speed.json").get("models", {})
    hz = lambda m, dev, k: H.get(m, {}).get(dev, {}).get(k)
    fps = lambda v: BEK if v is None else f(v, 1 if v >= 1 else 2)
    m_, t_ = hz("m1_ce", "mps", "fps"), hz("teacher", "mps", "fps")
    mac("hzMFps", fps(m_)); mac("hzMcFps", fps(hz("m1_ce", "cpu", "fps"))); mac("hzTchFps", fps(t_))
    mac("hzMSahne", f(16 / m_, 1) if m_ else BEK); mac("hzOran", f"{m_ / t_:.0f}" if m_ and t_ else BEK)
    for d, ad in (("mps", "hzYavasG"), ("cpu", "hzYavasC")):  # tek geçişin süresi, ilk öğrenciye göre
        u, v = hz("m1_ce", d, "one"), hz("s1_baseline", d, "one")
        mac(ad, f(u / v, 1) if u and v else BEK)
    # Telefon ölçümü (mobile/index.html, "Hız testi"): {"device": …, "browser": …, "one": ms, "ten": ms}; yoksa gelecek çalışma cümlesi
    tel = oku("phone.json")
    mac("telefonCumle", (rf"In the browser of a phone ({tel['device']}, {tel['browser']}, one thread, WebAssembly), one pass takes {tel['one']:.0f}\,ms and the 10 passes of a tile take {f(tel['ten'] / 1000, 1)}\,s, without a server."
                         if a.lang == "en" else
                         rf"Bir telefonun tarayıcısında ({tel['device']}, {tel['browser']}, tek iş parçacığı, WebAssembly) tek geçiş {tel['one']:.0f}\,ms, bir karonun 10 geçişi {f(tel['ten'] / 1000, 1)}\,s sürmektedir; sunucu gerekmez.")
        if tel else ("The ONNX student was prepared for serverless execution in a phone browser; measuring mobile browser latency is left for future work."
                   if a.lang == "en" else
                   "ONNX'e aktarılan öğrenci, telefon tarayıcısında sunucusuz çalışacak biçimde hazırlanmıştır; mobil tarayıcı gecikmesinin ölçümü gelecek çalışmaya bırakılmıştır."))
    G = oku("passes.json").get("runs", [])
    gc = lambda k: float(np.mean([r[k]["f1w"] for r in G]))
    mac("gcSabit", f(gc("sabit_20") - gc("sabit_1"), 1, True) if G else BEK)
    mac("gcGorunum", f(gc("gorunum_10") - gc("gorunum_1"), 1) if G else BEK)
    mac("gcSon", f(gc("gorunum_20") - gc("gorunum_10"), 1) if G else BEK)
    gu = lambda t, k: f(float(np.mean([r[t][k] for r in G])), 1) if G and k in G[0][t] else BEK
    mac("gcMiSabit", gu("sabit_10", "auc_MI")); mac("gcMiGor", gu("gorunum_10", "auc_MI"))
    g3 = lambda t, k: f(float(np.mean([r[t][k] for r in G])), 3) if G else BEK
    mac("gcCwTek", g3("sabit_1", "cwece")); mac("gcCwGor", g3("gorunum_10", "cwece")); mac("gcNllTek", g3("sabit_1", "nll")); mac("gcNllGor", g3("gorunum_10", "nll"))
    mac("gcHTek", gu("sabit_1", "auc_H")); mac("gcHSabit", gu("sabit_10", "auc_H")); mac("gcHGor", gu("gorunum_10", "auc_H"))
    mac("gcBulTek", gu("sabit_1", "bina_bul20_H")); mac("gcBulSabit", gu("sabit_10", "bina_bul20_H")); mac("gcBulGor", gu("gorunum_10", "bina_bul20_H"))
    # run_v2.py --tune: doğrulama bölümünde seçilen eğitim ayarı (recipe.json, sonuç klasöründe ya da bir üstünde)
    A = oku("recipe.json") or oku(os.path.join("..", "recipe.json"))
    if A:
        q = A["olcum"]
        ad = {"guclu": ("güçlü veri artırma", "stronger augmentation"),
              "uzun": ("uzun eğitim", "the longer schedule")}
        yaz = lambda on: ", ".join(f"{ad[k][not tr]} ({f(v['kazanc'], 2, True)}{' puan' if tr else ' points'})" for k, v in q.items() if k in ad and v["benimsendi"] == on)
        evet, hayir = yaz(True), yaz(False)
        s = [("Benimsenen: " if tr else "Adopted: ") + evet if evet else "", ("Benimsenmeyen: " if tr else "Not adopted: ") + hayir if hayir else ""]
        s = ". ".join(x for x in s if x) + "."
        if not evet and set(q) >= {"guclu", "uzun"}:
            g, u = (f(q[k]["kazanc"], 2, True) for k in ("guclu", "uzun"))
            s = (f"İkisi de benimsenmemiştir: bu ortalama daha güçlü veri artırmayla {g}, uzun eğitimle {u} puan değişmiştir." if tr else
                 f"Neither was adopted: stronger augmentation changed this mean by {g} points and the longer schedule by {u} points.")
        mac("aySonuc", s)
        mac("ayGuclu", f(abs(q["guclu"]["kazanc"]), 1))
        mac("ayAdim", f"{500 * A['epochs']:,}".replace(",", "." if tr else ","))
    else:
        mac("aySonuc", BEK)
        mac("ayGuclu", BEK)
        mac("ayAdim", BEK)
    # Görülmemiş olay: sınıf oranı düzeltmesiyle ve düzeltmesiz (sonek "H"). \\ol… önerilen öğrenci, \\ou… etiketsiz uyarlanmış hâli,
    # \\ok… depremi görmemiş kat ağı (prepare_folds.py, A); tabloda yalnızca ilki yer alır
    olay = []
    for dosya, on, aoi, h, kent in ((d, o, *k) for d, o in (("event.json", "ol"), ("event_uyum.json", "ou"), ("event_kat.json", "ok"))
                                    for k in (("AOI04", "K", "Kahramanmaraş"), ("AOI05", "M", "Malatya"))):
        E = oku(dosya).get("cities", {})
        for q, u in ((E.get(aoi), ""), (E.get(aoi, {}).get("ham"), "H")):
            ad = (r"\quad düzeltmesiz" if tr else r"\quad uncorrected") if u else kent
            ks = ("Auc", "AucCi", "Yak", "Isa", "Fb", "Yol", "YolUz", "Kapali", "Uzun", "UzunUz", "Rota", "RotaM", "RotaUz", "Kacan")
            if not q:
                for k in ks:
                    mac(on + h + k + u, BEK)
                if on == "ol":
                    olay.append((ad, *[BEK] * 8))
                continue
            R, B = [r["roads"] for r in q["runs"]], q["buildings"]
            o = lambda g: float(np.mean([g(r) for r in R]))
            sayi = lambda v: f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f(v, 1)
            kacan = lambda c: 100 * c[2][0] / max(c[2][0] + c[2][1], 1)  # kaçırılan yıkık binaların "hasarsız" denen payı
            v = dict(zip(ks, (f(B["auc"]["mean"] / 100, 3), ci([x / 100 for x in B["auc"]["ci95"]], 3), f(B["recall"]["mean"], 1),
                              f(B["precision"]["mean"], 1), f(B["f1"]["mean"], 1), sayi(o(lambda r: r["model"]["hit"])),
                              sayi(o(lambda r: r["expert"]["hit"])), str(R[0]["n_blocked"]), f(o(lambda r: r["model"]["length_pct"]), 1),
                              f(o(lambda r: r["expert"]["length_pct"]), 1),
                              *[f(o(lambda r, k=k: r["routes"][k]["blocked_pct"]), 1) for k in ("shortest", "model", "expert")],
                              f(float(np.mean([kacan(r["buildings"]["confusion"]) for r in q["runs"]])), 0))))
            for k in ks:
                mac(on + h + k + u, v[k])
            n = q["runs"][0]["buildings"]
            uz = (lambda x: "") if u else (lambda x: f" ({x})")  # uzman haritasının sonucu ilk satırda verilir
            if on == "ol":
                olay.append((ad, "" if u else f"{n['n']:,}".replace(",", "." if tr else ",") + f" ({n['grades'][2]})", v["Auc"], v["Yak"], v["Isa"],
                             "" if u else v["Kapali"], v["Yol"] + uz(v["YolUz"]), v["Uzun"] + uz(v["UzunUz"]), v["RotaM"] + uz(v["RotaUz"])))

    # Etiketsiz öz denetim (event_selfcheck.py): \\oz… xBD testi, \\og… görülmemiş 12 afet; sonek "H" düzeltmesiz
    Q = oku("selfcheck.json")
    for kume, on in (("test", "oz"), ("gorulmemis", "og")):
        for m, h in (("m1_ce", "M"), ("s1_baseline", "Base"), ("teacher", "Tch"), ("t2_convnext", "Conv")):
            for k, u in (("duzeltmeli", ""), ("ham", "H")):
                q = Q.get(kume, {}).get(m, {}).get(k)
                v = {"Sap": f(q["sapma"]["mean"], 1), "SapCi": ci(q["sapma"]["ci95"], 1), "Enb": f(q["en_buyuk_sapma"]["deger"], 1),
                     "Spe": f(q["spearman"]["mean"], 2), "SpeCi": ci(q["spearman"]["ci95"], 2), "Yik": f(q["pay_yikik"]["mean"], 1),
                     "Has": f(q["pay_hasarli"]["mean"], 1)} if q else {}
                b = q.get("bolge") if q else None
                if b:
                    v.update(Bol=f(100 * b["auc"]["mean"], 1), BolCi=ci([100 * x for x in b["auc"]["ci95"]], 1))
                for s in ("Sap", "SapCi", "Enb", "Spe", "SpeCi", "Yik", "Has", "Bol", "BolCi"):
                    mac(f"{on}{h}{s}{u}", v.get(s, BEK))
    b = Q.get("test", {}).get("m1_ce", {}).get("duzeltmeli", {}).get("bolge")
    mac("ozBolge", str(b["n"]) if b else BEK)

    # Sahadan gelen bina bilgisi (field_reports.py): \\sh<Küme><Ölçü><Ne>; küme T xBD testi, G görülmemiş 12 afet, K Kahramanmaraş, M Malatya
    F = oku("field_reports.json")
    ne = ("A", "B", "Taban", "Fark", "FarkCi", "Orta", "Kotu", "Yer", "Hata", "On", "Yuz")
    saha = []
    for k, h, u in (("test", "T", None), ("gorulmemis", "G", None), ("deprem", "K", "Kahramanmaraş"), ("deprem", "M", "Malatya")):
        q = F.get(k)
        al = (lambda n, m, i: q["sonuc"][n][m][("once", "sonra", "taban")[i]]) if not u else (lambda n, m, i: q["sonuc"][n]["afetler"][u][m][i])
        for m, s in (("dogruluk", "D"), ("makro", "Mk"), ("sapma", "S"), ("guven", "G")):
            v = {}
            if q:
                v = {"A": f(al("25", m, 0), 1), "B": f(al("25", m, 1), 1), "Taban": f(al("25", m, 2), 1), "Fark": f(al("25", m, 1) - al("25", m, 0), 1, True),
                     "On": f(al("10", m, 1), 1), "Yuz": f(al("100", m, 1), 1)}
                if not u:
                    z, g = q["sonuc"]["25"][m], q["dayaniklilik"]
                    v.update(FarkCi=ci(z["fark_ci95"], 1, True), Orta=f(z["fark_ortanca"], 1, True), Kotu=f(z["fark_en_kotu"], 1, True),
                             Yer=f(g["5 yerden"][m]["sonra"], 1), Hata=f(g["%20 hatalı"][m]["sonra"], 1))
            for e in ne:
                mac(f"sh{h}{s}{e}", v.get(e, BEK))
        for j, (m, et) in enumerate((("dogruluk", ("Doğruluk", "Accuracy")), ("makro", ("Makro F1", "Macro F1")), ("sapma", ("Güven farkı", "Confidence gap")))):
            grup = {"T": ("xBD testi, {n} afet", "xBD test split, {n} disasters"), "G": ("Görülmemiş {n} afet", "{n} unseen disasters")}.get(h, (u, u))[0 if tr else 1]
            saha.append((grup.format(n=q["n_afet"] if q else "?") if j == 0 else "", et[0 if tr else 1],
                         (f(al("25", m, 2), 1) if m != "sapma" else "--") if q else BEK,
                         *([f(al("25", m, 0), 1), *[f(al(str(n), m, 1), 1) for n in F["N"]]] if q else [BEK] * 5)))
    for k, s in (("rastgele", "Ras"), ("derece", "Der"), ("belirsizlik", "Bel")):  # hangi binalara bakılmalı (field_choice.py, doğrulama bölümü)
        q = oku("field_choice.json").get(k)
        mac("se" + s, f(q["makro"], 1) if q else BEK)
    mac("shLam", f"{F['lam']:g}".replace(".", "{,}" if tr else ".") if F else BEK)
    mac("shAfetT", str(F["test"]["n_afet"]) if F else BEK)
    mac("shGN", f"{F['gorulmemis']['n_bina']:,}".replace(",", "." if tr else ",") if F else BEK)
    afet25 = F.get("gorulmemis", {}).get("sonuc", {}).get("25", {}).get("afetler", {})
    for u, h in (("tonga-volcano", "Ton"), ("stvincent-volcano", "Vin")):  # haritanın en kötü olduğu iki afet
        for e, m, i in (("A", "dogruluk", 0), ("B", "dogruluk", 1), ("G", "guven", 0)):
            mac(f"sh{h}{e}", f(afet25[u][m][i], 1) if u in afet25 else BEK)
    for u, h in (("Kahramanmaraş", "K"), ("Malatya", "M")):  # düzeltilen haritayla yol riski
        for k, s, n in (("bulunan", "Yol", 0), ("uzunluk", "Uz", 1), ("rota", "Rota", 1), ("yikik_yakalama", "Yak", 1), ("yikik_isabet", "Isa", 1)):
            for z, e in (("once", "A"), ("sonra", "B")):
                mac(f"sh{h}{s}{e}", f(F["yol"][u][z][k], n) if F.get("yol") else BEK)

    # Yeni bir afette haritayı ne iyileştirir (fold_stats.py): \\yo<Yol><Ölçü><Ne>; yol U etiketsiz uyarlama, K daha çok afetle eğitim, I ikisi birden.
    # Ne: A yalnızca xBD ile eğitilen ağ, B değiştirilmiş, F fark, FCi aralığı, N artan afet sayısı. \\yoX<A|B|U><Ölçü><Ne>: xBD testi (iki kat, uyarlama)
    yeni_olay = [["xBD" if v in "0U" else ("xBD + 6 afet" if tr else "xBD + 6 disasters"), "" if v in "0K" else r"\checkmark"] for v in "0UKI"]
    for v, h in (("uyum", "U"), ("kat", "K"), ("ikisi", "I")):
        for dosya, olcut in (("piksel", (("f1_loc", "Loc"), ("f1w", "Fw"), ("f1m", "Fm"), ("f1_dmg", "Fh"), ("f1_des", "Fy"), ("rec_des", "Yk"))),
                             ("bina", (("dogruluk", "D"), ("sapma", "S"), ("dogruluk_25", "DB"), ("sapma_25", "SB"), ("makro", "Mk"), ("makro_25", "MkB")))):
            q = oku(os.path.join("yeni", f"{v}_{dosya}.json")).get("sonuc", {})
            for k, s in olcut:
                z = q.get(k)
                for e, x in (("A", lambda: f(z["once"], 1)), ("B", lambda: f(z["sonra"], 1)), ("F", lambda: f(z["fark"], 1, True)),
                             ("FCi", lambda: ci(z["fark_ci95"], 1, True)), ("N", lambda: str(z["artan"])), ("Orta", lambda: f(z["fark_ortanca"], 1, True))):
                    mac(f"yo{h}{s}{e}", x() if z else BEK)
                if dosya == "piksel":  # en çok gerileyen ve en çok gelişen afet
                    d = sorted((y - x, o) for o, (x, y) in z["olay"].items()) if z else None
                    for e, i in (("Az", 0), ("Art", -1)):
                        mac(f"yo{h}{s}{e}", f(d[i][0], 1, True) if d else BEK)
                        mac(f"yo{h}{s}{e}Ad", EBD[d[i][1]][not tr].split(",")[0] if d else BEK)
                mac(f"yo{h}{s}Fs", f(abs(z["fark"]), 1) if z else BEK)  # işaretsiz
                if s not in ("Fm", "Mk", "MkB", "Fh", "Fy", "Yk"):
                    yeni_olay["0UKI".index(h)].append(rf"\yo{h}{s}B")
                    if h == "U":
                        yeni_olay[0].append(rf"\yoU{s}A")
    # \\yoG…: aynı karşılaştırma sınıf oranı düzeltmesi olmadan; \\yoKTohum tohum sayısı; \\ok<Kent><Ölçü>B: kat A ağı, 25 saha bildiriminden sonra
    nk = oku(os.path.join("yeni", "kat_piksel.json")).get("n_tohum", 0)
    mac("yoKTohum", (("tek tohum", "iki tohum", "üç tohum") if tr else ("one seed", "two seeds", "three seeds"))[nk - 1] if nk else BEK)
    mac("yoKMetin", "" if not 0 < nk < 3 else ((" (tek eğitim)", " (iki eğitim)") if tr else (" (one seed)", " (two seeds)"))[nk - 1])
    mac("yoKHaric", "" if not 0 < nk < 3 else (r" Daha çok afetle eğitilen ağlarda grup başına \yoKTohum{} vardır." if tr else r" The networks trained with more disasters have \yoKTohum{} per group."))
    mac("yoKNot", "" if not 0 < nk < 3 else (r" Altı afetin eklendiği satırlar \yoKTohum{} iledir." if tr else r" The rows with six more disasters use \yoKTohum{} only."))
    for dosya, olcut in (("piksel", (("f1_loc", "Loc"), ("f1w", "Fw"), ("f1m", "Fm"))), ("bina", (("dogruluk", "D"), ("dogruluk_25", "DB")))):
        q = oku(os.path.join("yeni", f"kat_{dosya}_ham.json")).get("sonuc", {})
        for k, s in olcut:
            z = q.get(k)
            for e, x in (("A", lambda: f(z["once"], 1)), ("B", lambda: f(z["sonra"], 1)), ("F", lambda: f(z["fark"], 1, True)),
                         ("FCi", lambda: ci(z["fark_ci95"], 1, True)), ("N", lambda: str(z["artan"]))):
                mac(f"yoG{s}{e}", x() if z else BEK)
    q = oku(os.path.join("yeni", "kat_buyuk.json")).get("sonuc", {})  # \\yoC…: A yalnız xBD ile eğitilen ConvNeXt-Tiny, B xBD + 6 afetle eğitilen önerilen ağ
    for k, s in (("f1_loc", "Loc"), ("f1w", "Fw"), ("f1m", "Fm")):
        z = q.get(k)
        for e, x in (("A", lambda: f(z["once"], 1)), ("B", lambda: f(z["sonra"], 1)), ("F", lambda: f(z["fark"], 1, True)),
                     ("FCi", lambda: ci(z["fark_ci95"], 1, True)), ("N", lambda: str(z["artan"]))):
            mac(f"yoC{s}{e}", x() if z else BEK)
    q = oku(os.path.join("yeni", "guclu_piksel.json")).get("sonuc", {})  # \\yoA…: xBD doğrulamasında elenen güçlü veri artırma, görülmemiş 12 afette
    for k, s in (("f1w", "Fw"), ("f1m", "Fm"), ("f1_loc", "Loc")):
        z = q.get(k)
        for e, x in (("F", lambda: f(z["fark"], 1, True)), ("FCi", lambda: ci(z["fark_ci95"], 1, True)), ("N", lambda: str(z["artan"]))):
            mac(f"yoA{s}{e}", x() if z else BEK)
    q = oku(os.path.join("yeni", "bildirim_ham.json")).get("sonuc", {})  # saha bildirimleri düzeltilmemiş haritadan başlarsa (A düzeltilmiş, B düzeltilmemiş)
    for k, s in (("dogruluk", "D"), ("dogruluk_25", "DB")):
        for e, x in (("A", "once"), ("B", "sonra")):
            mac(f"yoB{s}{e}", f(q[k][x], 1) if q else BEK)
    q = oku("field_reports_katA.json")
    for u, h in (("Kahramanmaraş", "K"), ("Malatya", "M")):
        z = q["deprem"]["sonuc"]["25"]["afetler"][u] if q else None
        for e, i in (("A", 0), ("B", 1)):
            mac(f"ok{h}D{e}", f(z["dogruluk"][i], 1) if z else BEK)
        for k, s, n in (("bulunan", "Yol", 0), ("uzunluk", "Uz", 1), ("rota", "Rota", 1), ("yikik_yakalama", "Yak", 1), ("yikik_isabet", "Isa", 1)):
            mac(f"ok{h}{s}B", f(q["yol"][u]["sonra"][k], n) if q.get("yol") else BEK)
    for dosya, olcut in (("piksel", (("f1_loc", "Loc"), ("f1w", "Fw"))), ("bina", (("dogruluk", "D"), ("sapma", "S"), ("dogruluk_25", "DB")))):
        q = oku(os.path.join("yeni", f"kat_{dosya}_haric.json")).get("sonuc", {})  # \\yoH…: daha çok afetle eğitim, Laura ve Delta olmadan
        for k, s in olcut:
            z = q.get(k)
            mac(f"yoH{s}F", f(z["fark"], 1, True) if z else BEK)
            mac(f"yoH{s}FCi", ci(z["fark_ci95"], 1, True) if z else BEK)
    for v, h in (("kat_A", "A"), ("kat_B", "B"), ("uyum", "U")):
        q = oku(os.path.join("yeni", f"{v}_xbd.json")).get("sonuc", {})
        for k, s in (("f1w", "Fw"), ("f1m", "Fm"), ("f1_loc", "Loc")):
            z = q.get(k)
            for e, x in (("B", lambda: f(z["sonra"], 1)), ("F", lambda: f(z["fark"], 1, True)), ("FCi", lambda: ci(z["fark_ci95"], 1, True))):
                mac(f"yoX{h}{s}{e}", x() if z else BEK)

    # Görülmemiş 12 afet: \\gy<Model><Olcut> bütün görüntüler, sonek O olayların eşit ağırlıklı ortalaması; \\dgy<A><B><Olcut> farklar;
    # \\gyTr… 2023 Türkiye depremleri, resmî ölçüt
    Y = oku("unseen.json") or oku(os.path.join("..", "results_v2_unseen", "unseen.json"))
    ym, binlik = Y.get("models", {}), lambda n: f"{n:,}".replace(",", "." if tr else ",")
    mac("gyN", binlik(Y["n_images"]) if Y else BEK)
    olcut, tur = (("f1w", "Fw"), ("f1m", "Fm"), ("f1_loc", "Loc"), ("f1_des", "Fy")), (("havuz", ""), ("olay_ort", "O"))
    for m, h in GY.items():
        for k, s in olcut:
            for t, e in tur:
                q = ym[m]["cm_adj"][k][t] if m in ym else None
                mac(f"gy{h}{s}{e}", f(q["mean"], 1) if q else BEK)
                mac(f"gy{h}{s}{e}Ci", ci(q["ci95"], 1) if q else BEK)
        for g, k, s, n in (("bins_k_adj", "cwece", "Cw", 3), ("bins_k", "cwece", "CwHam", 3), ("unc", "auc", "Auc", 1), ("unc", "bina_auc", "BAuc", 1),
                           ("unc", "bina_hata", "BHata", 1), ("unc", "bina_bul20", "BBul", 1)):
            for t, e in tur:
                q = ym[m][g][k][t] if m in ym else None
                mac(f"gy{h}{s}{e}", f(q["mean"], n) if q else BEK)
                mac(f"gy{h}{s}{e}Ci", ci(q["ci95"], n) if q else BEK)
    for x, y in (("m1_ce", "s1_baseline"), ("m1_ce", "b1_fcsiam"), ("m1_ce", "b2_tinycd"), ("t2_convnext", "m1_ce"), ("m1_ens", "m1_ce")):
        for k, s in olcut:
            for t, e in tur:
                q = Y.get("pairs", {}).get(f"{x}-{y}|{k}", {}).get(t)
                mac(f"dgy{GY[x]}{GY[y]}{s}{e}", f(q["diff"], 1, True) if q else BEK)
                mac(f"dgy{GY[x]}{GY[y]}{s}{e}Ci", ci(q["ci95"], 1, True) if q else BEK)
    for m, h in GY.items():  # sınıf oranı düzeltmesi: \\hgy… düzeltmesiz değer, \\kgy… düzeltilmiş − düzeltilmemiş
        for k, s in (("f1w", "Fw"), ("f1m", "Fm"), ("f1_des", "Fy"), ("cwece", "Cw")):
            for t, e in tur:
                q = Y.get("pairs", {}).get(f"{m}-ham|{k}", {}).get(t)
                mac(f"hgy{h}{s}{e}", f(q["ham"], 1) if q else BEK)
                mac(f"kgy{h}{s}{e}", f(q["diff"], 1, True) if q else BEK)
                mac(f"kgy{h}{s}{e}Ci", ci(q["ci95"], 1, True) if q else BEK)
    YT = oku("unseen_tr.json") or oku(os.path.join("..", "results_v2_unseen_tr", "unseen.json"))  # aynı olayın 944 çiftinin tamamı
    for k, s in XV.items():
        q = YT.get("models", {}).get("m1_ce", {}).get("x2_dec", {}).get(k, {}).get("earthquake-turkey")
        mac("gyTr" + s, f(q["mean"], 1) if q else BEK)
        q = YT.get("models", {}).get("m1_ce", {}).get("x2t_dec", {}).get(k, {}).get("earthquake-turkey")  # MambaBDA'nın sayımıyla
        mac("gyTrT" + s, f(q["mean"], 1) if q else BEK)

    # Karmaşıklık matrisi (satır yüzdesi) ve testte sınıf payları
    cm = "cm_adj" if S.get("karar") == "duzeltilmis" else "cm"
    cms = {m: [np.load(p)[cm].sum(0) for p in sorted(glob.glob(os.path.join(a.dir, "topluluk" if m == "m1_ens" else "seed*", m + ".npz")))] for m in MOD}
    for m, c in cms.items():
        n = np.mean([100 * x / x.sum(1, keepdims=True) for x in c], 0) if c else None
        for i, r in enumerate("ANDY"):
            for j, s in enumerate("ANDY"):
                mac(f"cm{MOD[m]}{r}{s}", f(n[i, j], 1) if c else BEK)
    c = next(c for c in cms.values() if c)[0]
    for r, v in zip("NDY", 100 * c[1:].sum(1) / c[1:].sum()):
        mac(f"payTest{r}", f(v, 1))
    open(os.path.join(a.out, f"sayilar_{a.lang}.tex"), "w").write("\n".join(out) + "\n")

    # Tablo gövdeleri
    W = lambda name, rows: open(os.path.join(a.out, f"tablo_{name}_{a.lang}.tex"), "w").write("\n".join(rows) + "\n")
    row = lambda *c: " & ".join(c) + r" \\"
    ad, var = {m: v + r"$^\ddagger$" * (m in tek) for m, v in NAME[a.lang].items()}, [m for m in MOD if m in M]
    iyi = lambda k, get: (min if k in KAL else max)(var, key=get)
    kalin = lambda t, on: rf"\textbf{{{t}}}" if on else t

    def hucre(m, k):
        if m not in M:
            return BEK
        q = M[m][k]
        return kalin(f(q["mean"], 1), f(q["mean"], 1) == f(M[iyi(k, lambda x: M[x][k]["mean"])][k]["mean"], 1)) + (  # yazılan basamakta eşit olanların hepsi kalın
            rf"{{\tiny$\,\pm${f(q['std'], 1)}}}" if q["std"] is not None else "")

    W("olay", [row(*c) for c in olay])
    W("yeniolay", [row(*c) for c in yeni_olay])
    W("saha", [("\\addlinespace\n" if i and i % 3 == 0 else "") + row(*c) for i, c in enumerate(saha)])
    gm, rows = ["s1_baseline", "m1_ce", "t2_convnext"], []
    yv = lambda k, t: [ym[m]["cm_adj"][k][t]["mean"] if m in ym else None for m in gm]
    for o in sorted(EBD, key=lambda o: -Y["olaylar"].get(o, 0)) if Y else EBD:
        q = [yv(k, o) if Y and o in Y["olaylar"] else [None] * 3 for k in ("f1_loc", "f1w")]
        rows.append(row(EBD[o][not tr], binlik(Y["olaylar"][o]) if Y and o in Y["olaylar"] else BEK,
                        *[BEK if v is None else kalin(f(v, 1), v == max(x for x in g if x is not None)) for g in q for v in g]))
    rows.append(r"\midrule")
    for t, b in (("havuz", ("Bütün çiftler", "All pairs")), ("olay_ort", ("Olay ortalaması", "Mean over events"))):
        q = [yv(k, t) if Y else [None] * 3 for k in ("f1_loc", "f1w")]
        rows.append(row(b[not tr], (binlik(Y["n_images"]) if Y else BEK) if t == "havuz" else "",
                        *[BEK if v is None else kalin(f(v, 1), v == max(x for x in g if x is not None)) for g in q for v in g]))
    W("gorulmemis", rows)
    us = ("auc_H", "auc_MI", "bina_hata", "bina_auc_H", "bina_bul20_H", "bina_kalan20")
    uv = [m for m in UNCS if m in U]
    ub = lambda k: (min if k in ("bina_hata", "bina_kalan20") else max)(uv, key=lambda m: U[m][k]["mean"]) if uv else None
    W("belirsizlik", [row(ad[m], *[BEK if m not in U else kalin(f(U[m][k]["mean"], 1), f(U[m][k]["mean"], 1) == f(U[ub(k)][k]["mean"], 1)) + (
        rf"{{\tiny$\,\pm${f(U[m][k]['std'], 1)}}}" if U[m][k]["std"] is not None else "") for k in us]) for m in UNCS])
    rows = []
    for m, dev, d in (("teacher", "mps", "GPU"), ("s1_baseline", "mps", "GPU"), ("m1_ce", "mps", "GPU"), ("m1_ce", "cpu", "CPU")):
        q = H.get(m, {}).get(dev)
        rows.append(row(ad[m].split(" (")[0], d, "100" if m == "teacher" else "10", *([f(q[k], 1) for k in ("one", "seq", "batch")] + [fps(q["fps"])] if q else [BEK] * 4)))
    W("hiz", rows)
    W("ana", [row(ad[m], *[f(v, 2) for v in BOY[m]], *[hucre(m, k) for k in ("f1w", "f1m", "f1_no", "f1_dmg", "f1_des", "f1_loc")]) for m in MOD])

    KS = ("f1w", "f1m", "ece", "cwece", "nll")
    ham = lambda m, k: D[m][k]["ham"] if D else M[m][k]["mean"]
    W("kal", [row(ad[m], *[kalin(f(ham(m, k), nd(k)), f(ham(m, k), nd(k)) == f(ham(iyi(k, lambda x: ham(x, k)), k), nd(k))) if m in M and k in M[m] else BEK for k in KS],
                  *[kalin(f(M[m][k]["mean"], nd(k)), f(M[m][k]["mean"], nd(k)) == f(M[iyi(k, lambda x: M[x][k]["mean"])][k]["mean"], nd(k))) if m in D and k in D[m] else BEK for k in KS])
              for m in MOD])

    son = "cwece" if all("cwece" in v for v in M.values()) else "ece"
    rows = []
    for x, y in PAIRS:
        c = []
        for q, k in ((PH, "f1w"), (PH, "f1m"), (P, "f1w"), (P, "f1m"), (P, son)):
            v = q.get(f"{x}-{y}|{k}")
            c.append(BEK if v is None else r"\makecell{" + kalin(f(v["diff"], nd(k), True), v["ci95"][0] * v["ci95"][1] > 0)
                     + rf"\\{{\tiny[{f(v['ci95'][0], nd(k), True)}; {f(v['ci95'][1], nd(k), True)}]}}}}")
        kisa = lambda m: ad[m].split(" (")[0]
        rows.append(row(rf"\makecell[l]{{{kisa(x)}\\$-$ {kisa(y)}}}", *c))
    W("fark", rows)

    A = S["per_disaster"]
    ana = "m1_ce" if "m1_ce" in M else "s1_baseline"
    W("afet", [row(DIS[d][0 if tr else 1], *map(str, N_IMG[d]), str(v["n"]), *[f(v[m], 1) if m in v else BEK for m in AFET])
               for d, v in sorted(A.items(), key=lambda z: -z[1][ana])])
    print(a.lang, len(out) - 1, "makro;", "tohum:", S["seeds"], "· bekleyen model:", ", ".join(m for m in MOD if m not in M) or "yok")


if __name__ == "__main__":
    main()
