"""ODAK — Afet Sonrası Bina Hasarı, Belirsizlik ve Yol Risk Haritası (Streamlit prototipi).

Çalıştırma:  streamlit run app.py --server.address 0.0.0.0
Telefon/tablet aynı ağdaysa  http://<bilgisayar-IP>:8501  adresinden açılır.
"""
from __future__ import annotations

import glob
import io
import json
import os
import platform
import socket

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from odak import viz
from journal_stats import MODELS
from odak.dil import EN
from odak.inference import CLASS_NAMES, benchmark, pick_device, predict_image, prior_weights
from odak.checkpoint import load_model
from odak.model import count_gmacs, count_params

ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(ROOT, "checkpoints")
EX_DIR = os.path.join(ROOT, "data", "examples")
CACHE_DIR = os.path.join(ROOT, "data", "cache")
RESULTS = os.path.join(ROOT, "results", "results.json")
FIELD = os.path.join(ROOT, "results", "dergi", "field_reports.json")  # field_reports.py çıktısı
FULL = os.path.join(ROOT, "results", "dergi")  # tam test bölümünün özeti (sonuc/results_v2 klasöründen kopyalanır)
MOBILE_ONNX = os.path.join(ROOT, "mobile", "student.onnx")

st.set_page_config(page_title="ODAK · Hasar ve Yol Riski", page_icon="🛰️", layout="wide")
st.sidebar.title("🛰️ ODAK")
DIL = st.sidebar.radio("Dil / Language", ["Türkçe", "English"], index=int(st.query_params.get("lang") == "en"), horizontal=True)


# ------------------------------------------------------------------ yardımcılar
def tr(metin: str) -> str:
    """Türkçe metni, İngilizce arayüz seçiliyse odak/dil.py'deki karşılığıyla değiştirir."""
    return EN.get(metin, metin) if DIL == "English" else metin


@st.cache_resource(show_spinner="Model yükleniyor… / Loading the model…")
def get_model(ckpt: str | None, device: str):
    model, meta = load_model(ckpt, device, merge=True)
    return model, meta, count_params(model), count_gmacs(model)


def read_rgb(src) -> np.ndarray:
    return np.array(Image.open(src).convert("RGB"))


def example_stems() -> list[str]:
    stems = []
    for p in sorted(glob.glob(os.path.join(EX_DIR, "*_pre_disaster.png"))):
        stem = os.path.basename(p)[: -len("_pre_disaster.png")]
        if os.path.exists(os.path.join(EX_DIR, f"{stem}_post_disaster.png")):
            stems.append(stem)
    return stems


def example_paths(stem: str):
    pre = os.path.join(EX_DIR, f"{stem}_pre_disaster.png")
    post = os.path.join(EX_DIR, f"{stem}_post_disaster.png")
    lab = os.path.join(EX_DIR, f"{stem}_post_disaster.json")
    return pre, post, (lab if os.path.exists(lab) else None)


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def qr_png(text: str) -> bytes:
    import qrcode

    buf = io.BytesIO()
    qrcode.make(text).save(buf, format="PNG")
    return buf.getvalue()


TRUST_HELP = ("Modelin kendi kararlarının doğru olma olasılığı, bina pikselleri üzerinde ortalanır; hasar etiketi gerekmez. Önerilen modelde, "
              "sınıf oranı düzeltmesi açıkken, xBD'nin test afetlerinde gerçek doğruluktan ortalama 2 puan ayrılmıştır. Modelin hiç görmediği 12 afette ise "
              "ayrılık ortalama 12 puandır: yeni bir afette bu sayıya güvenmeyin, aşağıya sahadan birkaç bina bilgisi girin. Öğretmende güvenilir değildir.")
SCENES = {"kahramanmaras-earthquake-2023": "Kahramanmaraş depremi, 2023 (modelin hiç görmediği afet)",
          "malatya-earthquake-2023": "Malatya, 2023 depremleri (karlı ve eğik görüntü; model burada başarısız)",
          "palu-tsunami": "Palu depremi ve tsunamisi, 2018", "santa-rosa-wildfire": "Santa Rosa yangını, 2017"}
GRADES = ["Bilinmiyor", "Hasarsız", "Hasarlı", "Yıkık"]


def trust_warning(trust: tuple | None, limit: float = 80):
    """Model kendi haritasına güvenmiyorsa kullanıcıyı uyarır (tahmini doğruluk < limit)."""
    if trust and trust[0] < limit:
        st.warning(tr("Bu haritaya temkinli yaklaşın: model, bina kararlarının yalnızca yaklaşık %{v:.0f}'inin doğru olduğunu tahmin ediyor. "
                      "Kar, bulut, gölge ya da eğik çekim buna yol açabilir. Kararları sahadan doğrulayın.").format(v=trust[0]))


def scene_name(stem: str) -> str:
    kind, _, no = stem.partition("_")
    return (tr(SCENES[kind]) if kind in SCENES else kind) + (f" · {int(no)}" if no.isdigit() else "")


def field_panel(name: str, res: dict, post: np.ndarray, label: dict | None, alpha: float):
    """Sahadan öğrenilen birkaç bina derecesiyle haritayı yeniden ayarlar (odak/field.py). Model yeniden eğitilmez."""
    truth = None
    if label:
        from prepare_xbd import rasterize
        truth = rasterize(label, post.shape[:2])[1]
    p, at, y = viz.buildings(res["label"], res["class_probs"], truth)
    use = np.flatnonzero(y > 0) if y is not None else np.arange(len(p))  # etiketli sahnede yalnızca derecesi bilinen binalar sorulur
    if len(use) < 10:
        st.info(tr("Bu görüntüde saha bilgisi için yeterli bina yok."))
        return
    st.markdown(tr("Aşağıdaki binalar **rastgele** seçildi. Sahada ne durumda olduklarını girin; harita bu bilgiyle yeniden ayarlanır, model yeniden eğitilmez."))
    if os.path.exists(FIELD):
        v = json.load(open(FIELD))["gorulmemis"]["sonuc"]["25"]
        st.caption(tr("Makaledeki sınama: 25 bina bilgisi, modelin hiç görmediği 12 afette doğru derecelendirilen bina payını %{a:.0f}'den %{b:.0f}'e çıkardı, "
                      "modelin kendi tahminindeki hatayı {c:.0f} puandan {d:.0f} puana indirdi.").format(
                          a=v["dogruluk"]["once"], b=v["dogruluk"]["sonra"], c=v["sapma"]["once"], d=v["sapma"]["sonra"]))
    c = st.columns(2)
    top = min(50, len(use) // 5 * 5)
    n = c[0].slider(tr("Sorulan bina sayısı"), 5, top, min(25, top), 5) if top > 5 else 5
    fill = y is not None and c[1].toggle(tr("Etiketten doldur (deneme)"), key=f"doldur_{name}",
                                         help=tr("Bu sahnenin uzman etiketi var; saha bilgisi yerine etiketteki dereceler kullanılır."))
    pick = np.random.default_rng(0).permutation(use)[:n]
    G = [tr(g) for g in GRADES]
    a, b = st.columns([1.35, 1])
    a.image(viz.numbered(post, at[pick]), caption=tr("Sahada bakılacak binalar"), width="stretch")
    ed = b.data_editor(pd.DataFrame({"no": np.arange(1, len(pick) + 1), "harita": [G[k + 1] for k in p[pick].argmax(1)],
                                     "saha": [G[y[k]] if fill else G[0] for k in pick]}),
                       hide_index=True, disabled=["no", "harita"], height=430, key=f"saha_{name}_{n}_{fill}_{DIL}", width="stretch",
                       column_config={"no": st.column_config.NumberColumn(tr("Bina no"), width="small"), "harita": st.column_config.TextColumn(tr("Haritada"), width="small"),
                                      "saha": st.column_config.SelectboxColumn(tr("Sahada"), options=G, required=True, width="small")})
    told = np.array([G.index(v) for v in ed["saha"]])
    if (told > 0).sum() < 5:
        st.info(tr("Düzeltme için en az 5 binanın durumunu girin."))
        st.session_state.pop("saha", None)
        return
    from odak import field
    t = field.fit(np.log(p[pick[told > 0]].clip(1e-6)), told[told > 0] - 1)
    new = recalibrated(res, t)
    st.session_state["saha"] = {"name": name, "t": t, "n": int((told > 0).sum())}
    a, b = st.columns(2)
    a.image(viz.overlay(post, res["label"], alpha), caption=tr("Önce: yalnızca modelin haritası"), width="stretch")
    b.image(viz.overlay(post, new["label"], alpha), caption=tr("Sonra: {n} bina bilgisiyle").format(n=int((told > 0).sum())), width="stretch")
    m, yuzde, once = st.columns(3), lambda v: tr("%{v:.0f}").format(v=v), lambda v: tr("önce {v}").format(v=v)
    old, now = (viz.self_check(r["label"], r["class_probs"]) for r in (res, new))
    if old and now:
        m[0].metric(tr("Tahmini doğruluk"), yuzde(now[0]), once(yuzde(old[0])), delta_color="off", delta_arrow="off", help=tr(TRUST_HELP))
        m[1].metric(tr("Hasarlı / yıkık bina alanı"), f"{yuzde(now[1])} / {yuzde(now[2])}", once(f"{yuzde(old[1])} / {yuzde(old[2])}"),
                    delta_color="off", delta_arrow="off")
    if y is not None:
        rest = np.setdiff1d(use, pick)
        if len(rest) >= 10:
            dogru = lambda q: 100 * (q.argmax(1) + 1 == y[rest]).mean()
            m[2].metric(tr("Gerçek doğruluk ({n} bina)").format(n=len(rest)), yuzde(dogru(field.apply(p[rest], t, 1))), once(yuzde(dogru(p[rest]))),
                        delta_color="off", delta_arrow="off", help=tr("Sorulmayan etiketli binalarda ölçülür. Tek sahnede bina az olduğu için bu sayı oynaktır."))
    st.caption(tr("Aynı sahnenin yol risk haritası (②) da bu düzeltmeyle çizilebilir."))


def recalibrated(res: dict, t: np.ndarray) -> dict:
    from odak import field
    q = field.apply(res["class_probs"], t).astype(np.float32)
    return {**res, "class_probs": q, "label": np.where(res["label"] > 0, q.argmax(0) + 1, 0).astype(np.uint8)}


def choose(widget, label: str, options: list, key: str, default, show, **kw):
    """Dil değişse de seçimi koruyan radio/selectbox (Streamlit seçimi ekranda yazan adıyla saklar; ad çevrilince seçim kaybolur)."""
    k = f"{key}_{DIL}"
    if k not in st.session_state:
        st.session_state[k] = st.session_state.get(f"{key}_son", default)
    value = st.session_state[f"{key}_son"] = widget(label, options, key=k, format_func=show, **kw)
    return value


def pair_input(key: str):
    """Örnek sahne ya da yükleme ile (pre, post, label_json) döndürür."""
    stems = example_stems()
    modes = ["Örnek sahne", "Kendi görüntüm"]
    mode = choose(st.radio, tr("Görüntü kaynağı"), modes, f"{key}_src", modes[0 if stems else 1], tr, horizontal=True)
    if mode == "Örnek sahne":
        if not stems:
            st.info(tr("`data/examples/` boş. xBD'den `*_pre_disaster.png`, `*_post_disaster.png` ve "
                      "`*_post_disaster.json` dosyalarını oraya kopyalayın."))
            return None, None, None, None
        stem = choose(st.selectbox, tr("Sahne"), stems, f"{key}_stem", stems[0], scene_name)
        pre_p, post_p, lab_p = example_paths(stem)
        label = json.load(open(lab_p)) if lab_p else None
        return read_rgb(pre_p), read_rgb(post_p), label, stem
    c1, c2, c3 = st.columns(3)
    pre_f = c1.file_uploader(tr("Afet öncesi (pre)"), type=["png", "jpg", "jpeg", "tif", "tiff"], key=f"{key}_pre")
    post_f = c2.file_uploader(tr("Afet sonrası (post)"), type=["png", "jpg", "jpeg", "tif", "tiff"], key=f"{key}_post")
    lab_f = c3.file_uploader(tr("xBD etiket JSON (harita için)"), type=["json"], key=f"{key}_lab")
    if not (pre_f and post_f):
        return None, None, None, None
    label = json.load(lab_f) if lab_f else None
    return read_rgb(pre_f), read_rgb(post_f), label, f"{pre_f.name}"


# ------------------------------------------------------------------ kenar çubuğu
st.sidebar.caption(tr("Hafif Siyam öğrenci model · MC Dropout · sınıf oranı düzeltmesi · OSM yol riski"))

device = st.sidebar.selectbox(tr("Cihaz"), sorted({pick_device(), "cpu"}, key=lambda d: d != pick_device()))
ckpts = sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt")) + glob.glob(os.path.join(CKPT_DIR, "*.pth")))
ckpt_names = [os.path.basename(c) for c in ckpts] or [tr("(kontrol noktası yok)")]
YENI = "student_v2.pt"  # dergi çalışmasının önerilen modeli (MobileNetV2, 4 derece)
ckpt_name = st.sidebar.selectbox(tr("Model ağırlığı (öğrenci / öğretmen)"), ckpt_names,
                                 index=next((ckpt_names.index(n) for n in (YENI, "student.pt") if n in ckpt_names), 0),
                                 help=tr("Eğitilen best.pt dosyalarını checkpoints/ klasörüne anlamlı adlarla kopyalayın "
                                        "(ör. teacher.pt, s1_baseline.pt) ve buradan karşılaştırın."))
ckpt = os.path.join(CKPT_DIR, ckpt_name) if ckpts else None
model, meta, n_params, gmacs = get_model(ckpt, device)
trained = meta["trained"]
is_teacher = meta.get("arch") == "teacher"
st.sidebar.caption(tr("Öğretmen (BayeSiamMTL yeniden kurulumu, Bayesyen Flipout) · baş: {head}" if is_teacher else
                     tr("Öğrenci (Siyam {net}, MC Dropout) · baş: {head}")).format(
                         net="Fast-SCNN" if meta.get("net", "fast") == "fast" else "MobileNetV2", head=meta.get("head")))

T = st.sidebar.slider(tr("MC geçiş sayısı (T)"), 1, 100 if is_teacher else 20, 100 if is_teacher else 10)
PRIOR = os.path.join(CKPT_DIR, "prior.json")  # class_prior.py çıktısı: sınıf oranı düzeltmesinin ağırlıkları
views = not is_teacher and st.sidebar.toggle(tr("Her geçişte farklı görünüm"), value=True,
                                             help=tr("Karo her geçişte başka yöne döndürülür ya da aynalanır, sonuçlar ortalanır. Hesap yükü artmaz."))
fix = os.path.exists(PRIOR) and st.sidebar.toggle(
    tr("Sınıf oranı düzeltmesi"), value=ckpt_name == YENI,
    help=tr("Eğitimde hasarlı alanlar sık örneklendiği için model hasarı abartır; düzeltme bunu geri alır. Çapraz entropiyle eğitilen modeller içindir. "
           "Yeni bir afette saha bildirimi gelene kadar, binaların çoğunun hasarlı olduğu bölgelerde ya da yıkık binayı kaçırmanın yanlış alarmdan kötü olduğu durumlarda kapatın."))
prior = prior_weights(PRIOR) if fix else None
batched = st.sidebar.toggle(tr("MC geçişlerini tek batch'te çalıştır"), value=is_teacher,
                            help=tr("Kapalı: T geçiş art arda. Açık: T kopya tek batch'te. Hangisinin hızlı olduğu cihaza bağlıdır."))

st.sidebar.divider()
st.sidebar.metric(tr("Parametre"), f"{n_params / 1e6:.2f} M")
st.sidebar.metric(tr("Tek geçiş"), f"{gmacs:.2f} GMAC")
st.sidebar.metric(tr("{T} MC geçiş toplamı").format(T=T), f"{gmacs * T:.2f} GMAC")
if not trained:
    st.sidebar.warning(tr("Eğitilmiş ağırlık yok: model **rastgele ağırlıklarla** çalışıyor. Çıktılar anlamsızdır; "
                         "yalnızca arayüz ve hız testi içindir."))

tab1, tab2, tab3, tab4 = st.tabs([tr(t) for t in ("① Karo Analizi", "② Yol Risk Haritası", "③ Deney Sonuçları", "④ Telefonda Çalıştır")])

# ------------------------------------------------------------------ 1. Karo analizi
with tab1:
    st.subheader(tr("Bina hasarı ve belirsizlik tahmini"))
    pre, post, label1, name = pair_input("t1")
    if pre is not None:
        if pre.shape != post.shape:
            st.error(tr("Görüntü boyutları farklı: {a} ve {b}. Afet öncesi ve sonrası hizalı olmalı.").format(a=pre.shape, b=post.shape))
        else:
            c = st.columns(4)
            unc_kind = c[0].selectbox(tr("Belirsizlik haritası"), ["Tahmin entropisi (toplam)", "Karşılıklı bilgi (epistemik)"], format_func=tr)
            alpha = c[1].slider(tr("Katman saydamlığı"), 0.1, 1.0, 0.55)
            c[2].caption(tr("Boyut: {w}×{h} · karo 256, kaydırma 128").format(w=pre.shape[1], h=pre.shape[0]))
            run = c[3].button(tr("▶ Analiz et"), type="primary", width="stretch")
            if run:
                bar = st.progress(0.0, text=tr("Karolar işleniyor… %{p:.0f}").format(p=0))
                res = predict_image(model, pre, post, T=T, batched=batched, views=views, prior=prior,
                                    progress=lambda f: bar.progress(f, text=tr("Karolar işleniyor… %{p:.0f}").format(p=f * 100)))
                bar.empty()
                st.session_state["t1"] = {"name": name, "res": res, "T": T}
            out = st.session_state.get("t1")
            if out and out["name"] == name:
                res = out["res"]
                unc = res["mutual_info"] if unc_kind.startswith("Karşılıklı") else res["entropy"]
                g = st.columns(4)
                g[0].image(pre, caption=tr("Afet öncesi"), width="stretch")
                g[1].image(post, caption=tr("Afet sonrası"), width="stretch")
                first, n_bld = viz.check_first(res["label"], res["class_probs"])
                g[2].image(viz.outline(viz.overlay(post, res["label"], alpha), first), width="stretch",
                           caption=tr("Hasar haritası (yeşil hasarsız · turuncu hasarlı · kırmızı yıkık · beyaz çerçeve: önce denetlenecek)"))
                g[3].image(viz.building_heatmap(unc, res["label"], post), caption=tr("{ad} (açık renk = belirsiz)").format(ad=tr(unc_kind)), width="stretch")
                trust = viz.self_check(res["label"], res["class_probs"])
                yuzde = lambda v: tr("%{v:.0f}").format(v=v)
                m = st.columns(3)
                m[0].metric(tr("Tahmini doğruluk"), yuzde(trust[0]) if trust else "–", help=tr(TRUST_HELP))
                m[1].metric(tr("Hasarlı / yıkık bina alanı"), f"{yuzde(trust[1])} / {yuzde(trust[2])}" if trust else "–",
                            help=tr("Tüm binaların hasarlı ve yıkık olma olasılıklarının ortalaması."))
                m[2].metric(tr("Önce denetlenecek bina"), f"{int(np.ceil(0.2 * n_bld))} / {n_bld}",
                            help=tr("Derecesi en belirsiz %20 bina. Uzman denetimine bunlardan başlanırsa yanlışların çoğu az emekle bulunur."))
                trust_warning(trust)
                m = st.columns(3)
                m[0].metric(tr("Karo sayısı"), res["n_tiles"])
                m[1].metric(tr("Karo başına ({T} MC)").format(T=out["T"]), f"{res['ms_per_tile']:.1f} ms")
                m[2].metric(tr("Karo/saniye (MC dâhil)"), f"{res['fps_per_tile']:.1f}")
                st.caption(tr("Hız, ilk karodaki ısınma etkisini dışlamak için karo sürelerinin medyanıdır. Cihaz: {d}").format(
                    d=f"{device} · {platform.processor() or platform.machine()}"))
                if st.toggle(tr("📋 Sahadan bilgi gir: birkaç binayla haritayı düzelt"), key="saha_ac"):
                    with st.container(border=True):
                        field_panel(name, res, post, label1, alpha)

# ------------------------------------------------------------------ 2. Yol risk haritası
with tab2:
    st.subheader(tr("Enkaz kaynaklı yol risk haritası ve güvenli rota"))
    st.caption(tr("R = (Yol ∩ Enkaz yayılımı) / Yol × 100 · R bir **risk göstergesidir**, "
                 "yolun fiziksel olarak kapandığının kanıtı değildir."))
    pre2, post2, label2, name2 = pair_input("t2")
    if pre2 is not None and label2 is None:
        st.warning(tr("Harita için xBD etiket JSON'u gerekir (piksel → coğrafi koordinat dönüşümü buradan kestirilir)."))
    elif pre2 is not None:
        from odak import geo

        c = st.columns([2, 1, 1, 1])
        source = c[0].radio(tr("Bina kaynağı"), ["Model tahmini", "Etiket (yer gerçeği)"], horizontal=True, format_func=tr,
                            help=tr("Yer gerçeği seçeneği, yol risk modülünü bina tahmininden bağımsız test etmek içindir."))
        buf_dmg = c[1].slider(tr("Hasarlı tamponu (m)"), 0.0, 6.0, 0.0, 0.5)
        buf_des = c[2].slider(tr("Yıkık tamponu (m)"), 5.0, 25.0, 12.5, 0.5,
                               help=tr("Varsayılanlar 2023 depremlerindeki gerçek kapalı yollarla ayarlandı."))
        red_thr = c[3].slider(tr("Kırmızı eşiği R (%)"), 5, 90, 25, 5)

        fr = st.session_state.get("saha")
        use_field = bool(fr and fr["name"] == name2) and st.toggle(
            tr("Sahadan gelen {n} bina bilgisiyle düzeltilmiş hasar haritasını kullan").format(n=fr["n"]), value=True)
        if st.button(tr("▶ Haritayı oluştur"), type="primary"):
            try:
                affine = geo.fit_pixel_to_lnglat(label2)
                if source == "Model tahmini":
                    bar = st.progress(0.0, text=tr("Hasar tahmini… %{p:.0f}").format(p=0))
                    res = predict_image(model, pre2, post2, T=T, batched=batched, views=views, prior=prior,
                                        progress=lambda f: bar.progress(f, text=tr("Hasar tahmini… %{p:.0f}").format(p=f * 100)))
                    bar.empty()
                    res = recalibrated(res, fr["t"]) if use_field else res
                    bld = geo.polygons_to_geo(geo.mask_to_polygons(res["label"]), affine)
                    lab_img, trust = res["label"], viz.self_check(res["label"], res["class_probs"])
                else:
                    bld = geo.gt_buildings(label2)
                    lab_img = trust = None
                H, W = post2.shape[:2]
                from shapely.geometry import box
                from shapely.affinity import affine_transform
                footprint = affine_transform(box(0, 0, W, H), affine)
                with st.spinner(tr("OSM yol ağı alınıyor (önbellekte yoksa internet gerekir)…")):
                    G = geo.load_roads(footprint.bounds, CACHE_DIR, date=label2.get("metadata", {}).get("roads_date"))
                st.session_state["t2"] = {"name": name2, "source": source, "bld": bld, "G": G, "affine": affine,
                                          "bounds": footprint.bounds, "lab_img": lab_img, "trust": trust, "points": []}
            except Exception as e:  # noqa: BLE001
                st.error(tr("Harita oluşturulamadı: {e}").format(e=e))

        sc = st.session_state.get("t2")
        if sc and sc["name"] == name2:
            import folium
            from streamlit_folium import st_folium

            bld = sc["bld"]
            utm = bld.estimate_utm_crs() if len(bld) else "EPSG:3857"
            debris = geo.debris_zones(bld, utm, buf_dmg, buf_des)
            edges = geo.road_risk(sc["G"], debris, utm, red_thr=red_thr)
            summ = geo.risk_summary(edges)

            m = st.columns(5)
            m[0].metric(tr("Bina"), len(bld))
            m[1].metric(tr("Hasarlı / yıkık"), f"{int((bld['cls'] == 2).sum())} / {int((bld['cls'] == 3).sum())}")
            m[2].metric(tr("Yüksek riskli yol"), tr("%{v:.1f}").format(v=summ["Yüksek"]))
            m[3].metric(tr("Orta riskli yol"), tr("%{v:.1f}").format(v=summ["Orta"]))
            m[4].metric(tr("Yol segmenti"), len(edges))
            trust_warning(sc.get("trust"))
            closed = label2.get("closures") or []
            if closed:
                st.info(tr("Bu sahnede uzmanlar deprem sonrası **{n} yol parçasını** kapalı işaretledi (haritada siyah kesikli çizgi). "
                           "Yüksek riskli yollar bunların **{k}** tanesiyle örtüşüyor.").format(n=len(closed), k=geo.closures_found(edges, closed)))

            w, s, e, n = sc["bounds"]
            fmap = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=17, tiles="OpenStreetMap",
                              control_scale=True)
            folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                             attr="Esri", name=tr("Uydu (Esri)")).add_to(fmap)
            img = viz.overlay(post2, sc["lab_img"], 0.55) if sc["lab_img"] is not None else post2
            folium.raster_layers.ImageOverlay(img, bounds=[[s, w], [n, e]], opacity=0.75, name=tr("Afet sonrası görüntü")).add_to(fmap)
            if len(debris):
                folium.GeoJson(debris.to_crs(4326)[["geometry"]], name=tr("Enkaz yayılımı"),
                               style_function=lambda _: {"color": "#555", "weight": 0, "fillColor": "#333", "fillOpacity": 0.35}).add_to(fmap)
            folium.GeoJson(bld[["cls", "geometry"]], name=tr("Binalar"),
                           style_function=lambda f: {"color": viz.HEX[f["properties"]["cls"]], "weight": 1,
                                                     "fillColor": viz.HEX[f["properties"]["cls"]], "fillOpacity": 0.6}).add_to(fmap)
            roads = edges.to_crs(4326).reset_index()
            roads["ad"] = roads["name"].astype(str) if "name" in roads else ""
            roads["R"], roads["seviye"] = roads["R"].round(1), roads["risk"].map(tr)
            folium.GeoJson(roads[["ad", "R", "risk", "seviye", "geometry"]], name=tr("Yol riski"),
                           style_function=lambda f: {"color": geo.RISK_COLORS[f["properties"]["risk"]], "weight": 6, "opacity": 0.9},
                           tooltip=folium.GeoJsonTooltip(["ad", "R", "seviye"], aliases=[tr("Yol"), "R (%)", "Risk"])).add_to(fmap)

            if closed:
                g = folium.FeatureGroup(tr("Gerçekte kapanan yollar"))
                for q in closed:
                    folium.PolyLine([(lat, lng) for lng, lat in q], color="#111", weight=3, dash_array="7", tooltip=tr("Gerçekte kapanan yol")).add_to(g)
                g.add_to(fmap)

            pts = sc["points"]
            for i, p in enumerate(pts):
                folium.Marker(p, tooltip=tr(["Başlangıç", "Hedef"][i]),
                              icon=folium.Icon(color=["blue", "purple"][i])).add_to(fmap)
            route_info = None
            if len(pts) == 2:
                route_info = geo.routes(edges, pts[0], pts[1])
                if route_info["normal"]:
                    folium.PolyLine(route_info["normal"]["coords"], color="#1f77b4", weight=5, dash_array="8",
                                    tooltip=tr("Normal en kısa rota")).add_to(fmap)
                if route_info["safe"]:
                    folium.PolyLine(route_info["safe"]["coords"], color="#8e44ad", weight=7, opacity=0.8,
                                    tooltip=tr("Güvenli rota (kırmızı yollardan kaçınır)")).add_to(fmap)
            folium.LayerControl().add_to(fmap)

            st.caption(tr("Haritaya **iki kez tıklayın**: 1. tık başlangıç, 2. tık hedef. Güvenli rota, Yüksek riskli yollara "
                         "20 kat maliyet vererek Dijkstra ile hesaplanır; başka yol yoksa riskli yoldan geçtiğini belirtir."))
            out = st_folium(fmap, height=620, use_container_width=True, returned_objects=["last_clicked"], key="t2map")
            click = (out or {}).get("last_clicked")
            if click:
                p = (round(click["lat"], 7), round(click["lng"], 7))
                if p not in pts and len(pts) < 2:
                    pts.append(p)
                    st.rerun()
            b1, b2 = st.columns([1, 4])
            if b1.button(tr("Noktaları sıfırla")):
                sc["points"] = []
                st.rerun()
            if route_info:
                nr, sr = route_info["normal"], route_info["safe"]
                txt = []
                if nr:
                    txt.append(tr("Normal rota: **{m:.0f} m**, {n} yüksek riskli segment").format(m=nr["length_m"], n=nr["risky_edges"]))
                if sr:
                    txt.append(tr("Güvenli rota: **{m:.0f} m**, {n} yüksek riskli segment").format(m=sr["length_m"], n=sr["risky_edges"])
                               + (tr(" (kaçınılamadı)") if sr["risky_edges"] else ""))
                else:
                    txt.append(tr("İki nokta arasında **yol bulunamadı**."))
                b2.markdown(" · ".join(txt))
            with st.expander(tr("Yol segmentleri tablosu (R değerleri)")):
                st.dataframe(roads[["ad", "width_m", "R", "seviye"]].sort_values("R", ascending=False), width="stretch")
                st.download_button(tr("GeoJSON indir"), roads[["ad", "R", "risk", "geometry"]].to_json(),
                                   file_name="yol_risk.geojson", mime="application/geo+json")

# ------------------------------------------------------------------ 3. Deney sonuçları
with tab3:
    st.subheader(tr("Karşılaştırma, ablasyon ve hız"))
    data = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}

    def fmt(v):
        return "—" if v is None or (isinstance(v, float) and v != v) else str(v)  # karışık türlü sütun Arrow uyarısı verir

    full = os.path.join(FULL, "summary.json")
    if os.path.exists(full):  # journal_stats.py ve xview2_stats.py çıktıları
        sm, x2 = json.load(open(full)), os.path.join(FULL, "xview2.json")
        x2 = json.load(open(x2)).get("models", {}) if os.path.exists(x2) else {}
        cell = lambda q, n=1: "—" if not q else f"{q['mean']:.{n}f} [{q['ci95'][0]:.{n}f}; {q['ci95'][1]:.{n}f}]"
        st.markdown(tr("**Resmî xBD test bölümünün tamamı** ({n} görüntü çifti, on afet, {t} tohum; ortalama ve %95 güven aralığı)").format(
            n=sm["n_images"], t=len(sm["seeds"])))
        st.dataframe(pd.DataFrame([{"Model": MODELS[m], tr("Ağırlıklı F1"): cell(q.get("f1w")), tr("Makro F1"): cell(q.get("f1m")),
                                    tr("Bina F1"): cell(q.get("f1_loc")), tr("Sınıf bazlı ECE"): cell(q.get("cwece"), 3),
                                    tr("xView2 puanı (4 sınıf)"): cell(x2.get(m, {}).get("x2_dec", {}).get("score"))}
                                   for m, q in sm["models"].items()]), width="stretch", hide_index=True)
        st.bar_chart(pd.DataFrame({tr("Ağırlıklı F1"): {MODELS[m]: q["f1w"]["mean"] for m, q in sm["models"].items()}}), horizontal=True, sort=False)
    with st.expander(tr("Ders aşamasının sonuçları: beş afet, 80 test görüntüsü (tam test bölümüyle karşılaştırılamaz)"),
                     expanded=not os.path.exists(full)):
        if data.get("comparison"):
            df = pd.DataFrame(data["comparison"]).rename(columns={
                "metric": tr("Metrik"), "paper": tr("Makalenin sonucu (Hertel vd., 2025)"),
                "reproduced": tr("Bizim tekrarladığımız sonuç"), "proposed": tr("Geliştirilmiş yöntem")})
            st.markdown(tr("**Karşılaştırma tablosu**"))
            st.dataframe(df.map(fmt), width="stretch", hide_index=True)
        if data.get("ablation"):
            ab = pd.DataFrame(data["ablation"])
            st.markdown(tr("**Ablasyon (xBD test seti)**"))
            st.dataframe(ab.rename(columns={"name": tr("Koşul"), "f1_weighted": tr("F1 (ağırlıklı)"), "f1_macro": tr("F1 (makro)"),
                                            "ece": "ECE"}).map(fmt), width="stretch", hide_index=True)
            if ab["f1_weighted"].notna().any():
                st.bar_chart(ab.set_index("name")["f1_weighted"])
        if data.get("speed"):
            st.markdown(tr("**Hız (256×256 karo, batch=1)**"))
            st.dataframe(pd.DataFrame(data["speed"]).map(fmt), width="stretch", hide_index=True)

    st.divider()
    st.markdown(tr("**Bu cihazda hız ölçümü**"))
    c = st.columns([1, 1, 2])
    runs = c[0].number_input(tr("Tekrar"), 10, 200, 30)
    if c[1].button(tr("⏱ Ölç")):
        with st.spinner(tr("Ölçülüyor…")):
            st.session_state["bench"] = [benchmark(model, 1, runs, False), benchmark(model, T, runs, False),
                                         benchmark(model, T, runs, True)]
    if st.session_state.get("bench"):
        b = st.session_state["bench"]
        st.dataframe(pd.DataFrame([{tr("Mod"): f"T={r['T']}" + (" (batch)" if r["batched"] else tr(" (ardışık)")),
                                    tr("ms (medyan)"): round(r["ms_median"], 2), "ms (p90)": round(r["ms_p90"], 2),
                                    "FPS": round(r["fps"], 1)} for r in b]), hide_index=True, width="stretch")
        label = c[2].text_input(tr("Cihaz adı (kaydetmek için)"), f"{device} · {platform.machine()}")
        if c[2].button(tr("results.json'a kaydet")):
            data.setdefault("speed", []).append({
                "device": label, "params_M": round(n_params / 1e6, 3), "gmac_single": round(gmacs, 3),
                "ms_T1": round(b[0]["ms_median"], 2), f"ms_T{T}_sequential": round(b[1]["ms_median"], 2),
                f"ms_T{T}_batched": round(b[2]["ms_median"], 2), "fps_mc": round(b[1]["fps"], 1),
                "trained_weights": trained})
            json.dump(data, open(RESULTS, "w"), ensure_ascii=False, indent=2)
            st.success(tr("Kaydedildi."))
            st.rerun()

# ------------------------------------------------------------------ 4. Telefon
with tab4:
    st.subheader(tr("Telefonu uç cihaz olarak kullanma"))
    ip = lan_ip()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(tr("**A) Saha ekibi arayüzü** — bu uygulamayı telefondan açın"))
        url_app = f"http://{ip}:8501"
        st.image(qr_png(url_app), width=220)
        st.code(url_app)
        st.caption(tr("Telefon ve bilgisayar aynı Wi-Fi'da olmalı. Sınıf ağı engellerse bilgisayarı telefonun "
                     "hotspot'una bağlayın. Uygulama `--server.address 0.0.0.0` ile başlatılmalı."))
    with c2:
        st.markdown(tr("**B) Model telefonun kendi işlemcisinde** — onnxruntime-web"))
        url_m = f"http://{ip}:8502"
        st.image(qr_png(url_m), width=220)
        st.code(url_m)
        if os.path.exists(MOBILE_ONNX):
            st.success(tr("`mobile/student.onnx` hazır ({mb:.1f} MB).").format(mb=os.path.getsize(MOBILE_ONNX) / 1e6))
        else:
            st.warning(tr("`mobile/student.onnx` yok. Önce: `python export_onnx.py`"))
        st.markdown(tr("Telefon sayfasının sunucusu:"))
        st.code("python -m http.server 8502 --directory mobile", language="bash")
        st.caption(tr("Telefondaki sayfa, T MC geçişini telefonun kendi işlemcisinde çalıştırıp ms/FPS değerini gösterir."))
