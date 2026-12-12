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
from odak.inference import CLASS_NAMES, benchmark, pick_device, predict_image
from odak.checkpoint import load_model
from odak.model import count_gmacs, count_params

ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(ROOT, "checkpoints")
EX_DIR = os.path.join(ROOT, "data", "examples")
CACHE_DIR = os.path.join(ROOT, "data", "cache")
RESULTS = os.path.join(ROOT, "results", "results.json")
MOBILE_ONNX = os.path.join(ROOT, "mobile", "student.onnx")

st.set_page_config(page_title="ODAK · Hasar ve Yol Riski", page_icon="🛰️", layout="wide")


# ------------------------------------------------------------------ yardımcılar
@st.cache_resource(show_spinner="Model yükleniyor…")
def get_model(ckpt: str | None, device: str):
    model, meta = load_model(ckpt, device)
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


def pair_input(key: str):
    """Örnek sahne ya da yükleme ile (pre, post, label_json) döndürür."""
    stems = example_stems()
    mode = st.radio("Görüntü kaynağı", ["Örnek sahne", "Kendi görüntüm"], horizontal=True, key=f"{key}_src",
                    index=0 if stems else 1)
    if mode == "Örnek sahne":
        if not stems:
            st.info("`data/examples/` boş. xBD'den `*_pre_disaster.png`, `*_post_disaster.png` ve "
                    "`*_post_disaster.json` dosyalarını oraya kopyalayın.")
            return None, None, None, None
        stem = st.selectbox("Sahne", stems, key=f"{key}_stem")
        pre_p, post_p, lab_p = example_paths(stem)
        label = json.load(open(lab_p)) if lab_p else None
        return read_rgb(pre_p), read_rgb(post_p), label, stem
    c1, c2, c3 = st.columns(3)
    pre_f = c1.file_uploader("Afet öncesi (pre)", type=["png", "jpg", "jpeg", "tif", "tiff"], key=f"{key}_pre")
    post_f = c2.file_uploader("Afet sonrası (post)", type=["png", "jpg", "jpeg", "tif", "tiff"], key=f"{key}_post")
    lab_f = c3.file_uploader("xBD etiket JSON (harita için)", type=["json"], key=f"{key}_lab")
    if not (pre_f and post_f):
        return None, None, None, None
    label = json.load(lab_f) if lab_f else None
    return read_rgb(pre_f), read_rgb(post_f), label, f"{pre_f.name}"


# ------------------------------------------------------------------ kenar çubuğu
st.sidebar.title("🛰️ ODAK")
st.sidebar.caption("Hafifletilmiş Bayesyen öğrenci model · MC Dropout · CORAL · OSM yol riski")

device = st.sidebar.selectbox("Cihaz", sorted({pick_device(), "cpu"}, key=lambda d: d != pick_device()))
ckpts = sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt")) + glob.glob(os.path.join(CKPT_DIR, "*.pth")))
ckpt_names = [os.path.basename(c) for c in ckpts] or ["(kontrol noktası yok)"]
ckpt_name = st.sidebar.selectbox("Model ağırlığı (öğrenci / öğretmen)", ckpt_names,
                                 index=ckpt_names.index("student.pt") if "student.pt" in ckpt_names else 0,
                                 help="Eğitilen best.pt dosyalarını checkpoints/ klasörüne anlamlı adlarla kopyalayın "
                                      "(ör. teacher.pt, s1_baseline.pt … s4_full.pt) ve buradan karşılaştırın.")
ckpt = os.path.join(CKPT_DIR, ckpt_name) if ckpts else None
model, meta, n_params, gmacs = get_model(ckpt, device)
trained = meta["trained"]
is_teacher = meta.get("arch") == "teacher"
st.sidebar.caption(("Öğretmen (BayeSiamMTL yeniden kurulumu, Bayesyen Flipout)" if is_teacher
                    else "Öğrenci (Siyam Fast-SCNN, MC Dropout)") + f" · baş: {meta.get('head')}")

T = st.sidebar.slider("MC geçiş sayısı (T)", 1, 100 if is_teacher else 20, 100 if is_teacher else 10)
batched = st.sidebar.toggle("MC geçişlerini tek batch'te çalıştır", value=is_teacher,
                            help="Kapalı: batch=1 × T ardışık geçiş (önerideki 15 FPS ölçütü). Açık: T kopya tek batch — daha hızlı, ayrıca raporlayın.")

st.sidebar.divider()
st.sidebar.metric("Parametre", f"{n_params / 1e6:.2f} M")
st.sidebar.metric("Tek geçiş", f"{gmacs:.2f} GMAC")
st.sidebar.metric(f"{T} MC geçiş toplamı", f"{gmacs * T:.2f} GMAC")
if not trained:
    st.sidebar.warning("Eğitilmiş ağırlık yok: model **rastgele ağırlıklarla** çalışıyor. Çıktılar anlamsızdır; "
                       "yalnızca arayüz ve hız testi içindir.")

tab1, tab2, tab3, tab4 = st.tabs(["① Karo Analizi", "② Yol Risk Haritası", "③ Deney Sonuçları", "④ Telefonda Çalıştır"])

# ------------------------------------------------------------------ 1. Karo analizi
with tab1:
    st.subheader("Bina hasarı ve belirsizlik tahmini")
    pre, post, _, name = pair_input("t1")
    if pre is not None:
        if pre.shape != post.shape:
            st.error(f"Görüntü boyutları farklı: {pre.shape} vs {post.shape}. Afet öncesi ve sonrası hizalı olmalı.")
        else:
            c = st.columns(4)
            unc_kind = c[0].selectbox("Belirsizlik haritası", ["Karşılıklı bilgi (epistemik)", "Tahmin entropisi (toplam)"])
            alpha = c[1].slider("Katman saydamlığı", 0.1, 1.0, 0.55)
            c[2].caption(f"Boyut: {pre.shape[1]}×{pre.shape[0]} · karo 256, kaydırma 128")
            run = c[3].button("▶ Analiz et", type="primary", width="stretch")
            if run:
                bar = st.progress(0.0, text="Karolar işleniyor…")
                res = predict_image(model, pre, post, T=T, batched=batched,
                                    progress=lambda f: bar.progress(f, text=f"Karolar işleniyor… %{f * 100:.0f}"))
                bar.empty()
                st.session_state["t1"] = {"name": name, "res": res, "T": T}
            out = st.session_state.get("t1")
            if out and out["name"] == name:
                res = out["res"]
                unc = res["mutual_info"] if unc_kind.startswith("Karşılıklı") else res["entropy"]
                g = st.columns(4)
                g[0].image(pre, caption="Afet öncesi", width="stretch")
                g[1].image(post, caption="Afet sonrası", width="stretch")
                g[2].image(viz.overlay(post, res["label"], alpha), caption="Hasar haritası (yeşil hasarsız · turuncu hasarlı · kırmızı yıkık)",
                           width="stretch")
                g[3].image(viz.heatmap(unc), caption=f"{unc_kind} (açık renk = belirsiz)", width="stretch")
                m = st.columns(5)
                m[0].metric("Karo sayısı", res["n_tiles"])
                m[1].metric(f"Karo başına ({out['T']} MC)", f"{res['ms_per_tile']:.1f} ms")
                m[2].metric("FPS (karo, MC dâhil)", f"{res['fps_per_tile']:.1f}", delta="hedef ≥ 15",
                            delta_color="normal" if res["fps_per_tile"] >= 15 else "inverse")
                stats = viz.class_stats(res["label"])
                m[3].metric("Yıkık bina pikseli", f"%{stats[3]:.1f}")
                m[4].metric("Ort. belirsizlik (bina)", f"{float(unc[res['label'] > 0].mean()) if (res['label'] > 0).any() else 0:.3f}")
                st.caption("Hız, ilk karodaki ısınma etkisini dışlamak için karo sürelerinin medyanıdır. "
                           f"Cihaz: {device} · {platform.processor() or platform.machine()}")

# ------------------------------------------------------------------ 2. Yol risk haritası
with tab2:
    st.subheader("Enkaz kaynaklı yol risk haritası ve güvenli rota")
    st.caption("R = (Yol tamponu ∩ Enkaz yayılımı) / Yol tamponu × 100 · R bir **risk göstergesidir**, "
               "yolun fiziksel olarak kapandığının kanıtı değildir.")
    pre2, post2, label2, name2 = pair_input("t2")
    if pre2 is not None and label2 is None:
        st.warning("Harita için xBD etiket JSON'u gerekir (piksel → coğrafi koordinat dönüşümü buradan kestirilir).")
    elif pre2 is not None:
        from odak import geo

        c = st.columns([2, 1, 1, 1])
        source = c[0].radio("Bina kaynağı", ["Model tahmini", "Etiket (yer gerçeği)"], horizontal=True,
                            help="Yer gerçeği seçeneği, yol risk modülünü bina tahmininden bağımsız test etmek içindir.")
        buf_dmg = c[1].slider("Hasarlı tamponu (m)", 2.0, 4.0, 3.0, 0.5)
        buf_des = c[2].slider("Yıkık tamponu (m)", 5.0, 10.0, 7.5, 0.5)
        red_thr = c[3].slider("Kırmızı eşiği R (%)", 20, 90, 50, 5)

        if st.button("▶ Haritayı oluştur", type="primary"):
            try:
                affine = geo.fit_pixel_to_lnglat(label2)
                if source == "Model tahmini":
                    bar = st.progress(0.0, text="Hasar tahmini…")
                    res = predict_image(model, pre2, post2, T=T, batched=batched,
                                        progress=lambda f: bar.progress(f, text=f"Hasar tahmini… %{f * 100:.0f}"))
                    bar.empty()
                    bld = geo.polygons_to_geo(geo.mask_to_polygons(res["label"]), affine)
                    lab_img = res["label"]
                else:
                    bld = geo.gt_buildings(label2)
                    lab_img = None
                H, W = post2.shape[:2]
                from shapely.geometry import box
                from shapely.affinity import affine_transform
                footprint = affine_transform(box(0, 0, W, H), affine)
                with st.spinner("OSM yol ağı alınıyor (önbellekte yoksa internet gerekir)…"):
                    G = geo.load_roads(footprint.bounds, CACHE_DIR)
                st.session_state["t2"] = {"name": name2, "source": source, "bld": bld, "G": G, "affine": affine,
                                          "bounds": footprint.bounds, "lab_img": lab_img, "points": []}
            except Exception as e:  # noqa: BLE001
                st.error(f"Harita oluşturulamadı: {e}")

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
            m[0].metric("Bina", len(bld))
            m[1].metric("Hasarlı / yıkık", f"{int((bld['cls'] == 2).sum())} / {int((bld['cls'] == 3).sum())}")
            m[2].metric("Yüksek riskli yol", f"%{summ['Yüksek']:.1f}")
            m[3].metric("Orta riskli yol", f"%{summ['Orta']:.1f}")
            m[4].metric("Yol segmenti", len(edges))

            w, s, e, n = sc["bounds"]
            fmap = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=17, tiles="OpenStreetMap",
                              control_scale=True)
            folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                             attr="Esri", name="Uydu (Esri)").add_to(fmap)
            img = viz.overlay(post2, sc["lab_img"], 0.55) if sc["lab_img"] is not None else post2
            folium.raster_layers.ImageOverlay(img, bounds=[[s, w], [n, e]], opacity=0.75, name="Afet sonrası görüntü").add_to(fmap)
            if len(debris):
                folium.GeoJson(debris.to_crs(4326)[["geometry"]], name="Enkaz yayılımı",
                               style_function=lambda _: {"color": "#555", "weight": 0, "fillColor": "#333", "fillOpacity": 0.35}).add_to(fmap)
            folium.GeoJson(bld[["cls", "geometry"]], name="Binalar",
                           style_function=lambda f: {"color": viz.HEX[f["properties"]["cls"]], "weight": 1,
                                                     "fillColor": viz.HEX[f["properties"]["cls"]], "fillOpacity": 0.6}).add_to(fmap)
            roads = edges.to_crs(4326).reset_index()
            roads["ad"] = roads["name"].astype(str) if "name" in roads else ""
            roads["R"] = roads["R"].round(1)
            folium.GeoJson(roads[["ad", "R", "risk", "geometry"]], name="Yol riski",
                           style_function=lambda f: {"color": geo.RISK_COLORS[f["properties"]["risk"]], "weight": 6, "opacity": 0.9},
                           tooltip=folium.GeoJsonTooltip(["ad", "R", "risk"], aliases=["Yol", "R (%)", "Risk"])).add_to(fmap)

            pts = sc["points"]
            for i, p in enumerate(pts):
                folium.Marker(p, tooltip=["Başlangıç", "Hedef"][i],
                              icon=folium.Icon(color=["blue", "purple"][i])).add_to(fmap)
            route_info = None
            if len(pts) == 2:
                route_info = geo.routes(sc["G"], edges, pts[0], pts[1])
                if route_info["normal"]:
                    folium.PolyLine(route_info["normal"]["coords"], color="#1f77b4", weight=5, dash_array="8",
                                    tooltip="Normal en kısa rota").add_to(fmap)
                if route_info["safe"]:
                    folium.PolyLine(route_info["safe"]["coords"], color="#8e44ad", weight=7, opacity=0.8,
                                    tooltip="Güvenli rota (kırmızı yollar hariç)").add_to(fmap)
            folium.LayerControl().add_to(fmap)

            st.caption("Haritaya **iki kez tıklayın**: 1. tık başlangıç, 2. tık hedef. Güvenli rota, Yüksek riskli yolları "
                       "saha ekibi doğrulayana kadar graftan çıkararak Dijkstra ile hesaplanır.")
            out = st_folium(fmap, height=620, use_container_width=True, returned_objects=["last_clicked"], key="t2map")
            click = (out or {}).get("last_clicked")
            if click:
                p = (round(click["lat"], 7), round(click["lng"], 7))
                if p not in pts and len(pts) < 2:
                    pts.append(p)
                    st.rerun()
            b1, b2 = st.columns([1, 4])
            if b1.button("Noktaları sıfırla"):
                sc["points"] = []
                st.rerun()
            if route_info:
                nr, sr = route_info["normal"], route_info["safe"]
                txt = []
                if nr:
                    txt.append(f"Normal rota: **{nr['length_m']:.0f} m**, {nr['risky_edges']} yüksek riskli segment")
                if sr:
                    txt.append(f"Güvenli rota: **{sr['length_m']:.0f} m**")
                else:
                    txt.append("Kırmızı yollar çıkarılınca **güvenli rota bulunamadı** (bölge erişilemez görünüyor).")
                b2.markdown(" · ".join(txt))
            with st.expander("Yol segmentleri tablosu (R değerleri)"):
                st.dataframe(roads[["ad", "width_m", "R", "risk"]].sort_values("R", ascending=False), width="stretch")
                st.download_button("GeoJSON indir", roads[["ad", "R", "risk", "geometry"]].to_json(),
                                   file_name="yol_risk.geojson", mime="application/geo+json")

# ------------------------------------------------------------------ 3. Deney sonuçları
with tab3:
    st.subheader("Karşılaştırma, ablasyon ve hız")
    st.caption("Değerler `results/results.json` dosyasından okunur (xBD beş afet alt kümesi, resmi test bölümü).")
    data = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}

    def fmt(v):
        return "—" if v is None or (isinstance(v, float) and v != v) else v

    if data.get("comparison"):
        df = pd.DataFrame(data["comparison"]).rename(columns={
            "metric": "Metrik", "paper": "Makalenin sonucu (Hertel vd., 2025)",
            "reproduced": "Bizim tekrarladığımız sonuç", "proposed": "Geliştirilmiş yöntem"})
        st.markdown("**Karşılaştırma tablosu**")
        st.dataframe(df.map(fmt), width="stretch", hide_index=True)
    if data.get("ablation"):
        ab = pd.DataFrame(data["ablation"])
        st.markdown("**Ablasyon (xBD test seti)**")
        st.dataframe(ab.rename(columns={"name": "Koşul", "f1_weighted": "F1 (ağırlıklı)", "f1_macro": "F1 (makro)",
                                        "ece": "ECE"}).map(fmt), width="stretch", hide_index=True)
        if ab["f1_weighted"].notna().any():
            st.bar_chart(ab.set_index("name")["f1_weighted"])
    if data.get("speed"):
        st.markdown("**Hız (256×256 karo, batch=1)**")
        st.dataframe(pd.DataFrame(data["speed"]).map(fmt), width="stretch", hide_index=True)

    st.divider()
    st.markdown("**Bu cihazda hız ölçümü**")
    c = st.columns([1, 1, 2])
    runs = c[0].number_input("Tekrar", 10, 200, 30)
    if c[1].button("⏱ Ölç"):
        with st.spinner("Ölçülüyor…"):
            st.session_state["bench"] = [benchmark(model, 1, runs, False), benchmark(model, T, runs, False),
                                         benchmark(model, T, runs, True)]
    if st.session_state.get("bench"):
        b = st.session_state["bench"]
        st.dataframe(pd.DataFrame([{"Mod": f"T={r['T']}" + (" (batch)" if r["batched"] else " (ardışık)"),
                                    "ms (medyan)": round(r["ms_median"], 2), "ms (p90)": round(r["ms_p90"], 2),
                                    "FPS": round(r["fps"], 1)} for r in b]), hide_index=True, width="stretch")
        label = c[2].text_input("Cihaz adı (kaydetmek için)", f"{device} · {platform.machine()}")
        if c[2].button("results.json'a kaydet"):
            data.setdefault("speed", []).append({
                "device": label, "params_M": round(n_params / 1e6, 3), "gmac_single": round(gmacs, 3),
                "ms_T1": round(b[0]["ms_median"], 2), f"ms_T{T}_sequential": round(b[1]["ms_median"], 2),
                f"ms_T{T}_batched": round(b[2]["ms_median"], 2), "fps_mc": round(b[1]["fps"], 1),
                "trained_weights": trained})
            json.dump(data, open(RESULTS, "w"), ensure_ascii=False, indent=2)
            st.success("Kaydedildi.")
            st.rerun()

# ------------------------------------------------------------------ 4. Telefon
with tab4:
    st.subheader("Telefonu uç cihaz olarak kullanma")
    ip = lan_ip()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**A) Saha ekibi arayüzü** — bu uygulamayı telefondan açın")
        url_app = f"http://{ip}:8501"
        st.image(qr_png(url_app), width=220)
        st.code(url_app)
        st.caption("Telefon ve bilgisayar aynı Wi-Fi'da olmalı. Sınıf ağı engellerse bilgisayarı telefonun "
                   "hotspot'una bağlayın. Uygulama `--server.address 0.0.0.0` ile başlatılmalı.")
    with c2:
        st.markdown("**B) Model telefonun kendi işlemcisinde** — onnxruntime-web")
        url_m = f"http://{ip}:8502"
        st.image(qr_png(url_m), width=220)
        st.code(url_m)
        if os.path.exists(MOBILE_ONNX):
            st.success(f"`mobile/student.onnx` hazır ({os.path.getsize(MOBILE_ONNX) / 1e6:.1f} MB).")
        else:
            st.warning("`mobile/student.onnx` yok. Önce: `python export_onnx.py`")
        st.markdown("Telefon sayfasının sunucusu:")
        st.code("python -m http.server 8502 --directory mobile", language="bash")
        st.caption("Telefondaki sayfa, T MC geçişini telefonun kendi işlemcisinde çalıştırıp ms/FPS değerini gösterir.")
