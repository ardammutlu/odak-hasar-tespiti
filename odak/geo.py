"""GIS modülü (2209-A, Bölüm 2.4): hasar maskesi -> poligon -> enkaz tamponu -> OSM yol
tamponu ile kesişim -> R oranı -> risk sınıfı -> kırmızı yollardan kaçınan güvenli rota.

Varsayılan tampon ve eşikler, 6 Şubat 2023 depremlerinde beş kentte uzmanların "kapalı" işaretlediği yollarla
ayarlanıp ölçülmüştür (evaluate_roads.py, results/road_validation.json).

xBD notu: xBD görüntüleri PNG'dir ve coğrafi üstveri içermez. Ancak etiket JSON'larında her
bina hem piksel (`xy`) hem coğrafi (`lng_lat`) WKT poligonuyla verilir. Bu köşe çiftlerinden
en küçük kareler ile piksel -> (boylam, enlem) afin dönüşümü kestirilir.
"""
from __future__ import annotations

import hashlib
import json
import os

import cv2
import geopandas as gpd
import networkx as nx
import numpy as np
from shapely import wkt
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

SUBTYPE_TO_CLASS = {"no-damage": 1, "minor-damage": 2, "major-damage": 2, "destroyed": 3}

# Yol türüne göre varsayılan genişlik (metre). Duyarlılık analizinde değiştirilebilir.
ROAD_WIDTH_M = {
    "motorway": 20, "trunk": 16, "primary": 14, "secondary": 12, "tertiary": 10,
    "unclassified": 8, "residential": 7, "living_street": 6, "service": 5,
}
DEFAULT_WIDTH_M = 7

RISK_COLORS = {"Yüksek": "#e61e1e", "Orta": "#f1c40f", "Düşük": "#2ecc40"}


# ---------------------------------------------------------------- xBD etiketleri
def load_label(src) -> dict:
    if isinstance(src, (str, os.PathLike)):
        with open(src) as f:
            return json.load(f)
    return json.load(src)


def fit_pixel_to_lnglat(label: dict) -> list[float]:
    """Piksel (x,y) -> (lng,lat) afin dönüşümü. shapely.affine_transform formatında döner:
    [a, b, d, e, xoff, yoff]  ->  lng = a·x + b·y + xoff,  lat = d·x + e·y + yoff."""
    xy = label["features"]["xy"]
    ll = label["features"]["lng_lat"]
    ll_by_uid = {f["properties"].get("uid"): f for f in ll}
    P, G = [], []
    for i, f in enumerate(xy):
        g = ll_by_uid.get(f["properties"].get("uid")) or (ll[i] if i < len(ll) else None)
        if g is None:
            continue
        pp = np.asarray(wkt.loads(f["wkt"]).exterior.coords)
        gg = np.asarray(wkt.loads(g["wkt"]).exterior.coords)
        if len(pp) == len(gg):
            P.append(pp)
            G.append(gg)
    if not P:
        raise ValueError("Etikette eşleşen bina yok; coğrafi dönüşüm kestirilemedi.")
    P, G = np.vstack(P), np.vstack(G)
    if len(np.unique(P, axis=0)) < 3:
        raise ValueError("Afin dönüşüm için en az 3 farklı nokta gerekir.")
    A = np.c_[P, np.ones(len(P))]
    coef, *_ = np.linalg.lstsq(A, G, rcond=None)  # 3x2
    (a, d), (b, e), (xoff, yoff) = coef
    return [a, b, d, e, xoff, yoff]


def gt_buildings(label: dict) -> gpd.GeoDataFrame:
    """Etiketteki (yer gerçeği) binalar, EPSG:4326. GIS modülünü model olmadan test etmek
    ve yol risk modülünü bina tahmininden bağımsız doğrulamak için."""
    rows = []
    for f in label["features"]["lng_lat"]:
        cls = SUBTYPE_TO_CLASS.get(f["properties"].get("subtype", "no-damage"))
        if cls:
            rows.append({"cls": cls, "geometry": wkt.loads(f["wkt"])})
    return gpd.GeoDataFrame(rows, columns=["cls", "geometry"], geometry="geometry", crs="EPSG:4326")


# ---------------------------------------------------------------- maske -> poligon
def mask_to_polygons(label_map: np.ndarray, min_area_px: int = 20) -> list[tuple[Polygon, int]]:
    """Piksel etiket haritası (1/2/3) -> (piksel poligonu, sınıf) listesi (OpenCV kontur)."""
    out = []
    for cls in (1, 2, 3):
        m = (label_map == cls).astype(np.uint8)
        if not m.any():
            continue
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < min_area_px or len(c) < 3:
                continue
            poly = Polygon(c.reshape(-1, 2) + 0.5).buffer(0)
            if not poly.is_empty:
                out.append((poly, cls))
    return out


def polygons_to_geo(polys, affine) -> gpd.GeoDataFrame:
    rows = [{"cls": c, "geometry": affine_transform(p, affine)} for p, c in polys]
    return gpd.GeoDataFrame(rows, columns=["cls", "geometry"], geometry="geometry", crs="EPSG:4326")


# ---------------------------------------------------------------- enkaz + yol
def debris_zones(buildings: gpd.GeoDataFrame, utm, buf_damaged=0.0, buf_destroyed=12.5) -> gpd.GeoDataFrame:
    """Yıkık bina: 12,5 m enkaz tamponu. Hasarlı ama ayakta kalan bina: varsayılan olarak tampon yok."""
    b = buildings[buildings["cls"] >= (2 if buf_damaged > 0 else 3)].to_crs(utm).copy()
    dist = b["cls"].map({2: buf_damaged, 3: buf_destroyed})
    b["geometry"] = [g.buffer(d) for g, d in zip(b.geometry, dist)]
    return b


def _cache_path(cache_dir, bounds, margin_m, date=None):
    key = hashlib.md5(json.dumps([round(v, 5) for v in bounds] + [margin_m] + ([date] if date else [])).encode()).hexdigest()[:12]
    return os.path.join(cache_dir, f"roads_{key}.graphml")


def load_roads(bounds_4326, cache_dir="data/cache", margin_m=150, date=None):
    """OSM sürülebilir yol ağı (OSMnx). Canlı demoda internet riski için graphml olarak önbelleğe alınır.
    `date` ("2023-02-05") verilirse ağın o günkü hâli kullanılır: yıkılan bir kent yeniden kurulurken yolları da değişir."""
    import osmnx as ox

    os.makedirs(cache_dir, exist_ok=True)
    ox.settings.cache_folder = os.path.join(cache_dir, "http")  # OSMnx HTTP önbelleği de burada
    path = _cache_path(cache_dir, bounds_4326, margin_m, date)
    if os.path.exists(path):
        return ox.load_graphml(path)
    w, s, e, n = bounds_4326
    dlat = margin_m / 111_320
    dlng = margin_m / (111_320 * max(np.cos(np.radians((s + n) / 2)), 1e-3))
    kept = ox.settings.overpass_settings
    if date:
        ox.settings.overpass_settings = kept + f'[date:"{date}T00:00:00Z"]'
    try:
        G = ox.graph_from_bbox((w - dlng, s - dlat, e + dlng, n + dlat), network_type="drive", truncate_by_edge=True)
    finally:
        ox.settings.overpass_settings = kept
    ox.save_graphml(G, path)
    return G


def _width(hw) -> float:
    if isinstance(hw, list):
        return max(ROAD_WIDTH_M.get(h.replace("_link", ""), DEFAULT_WIDTH_M) for h in hw)
    if isinstance(hw, str):
        return ROAD_WIDTH_M.get(hw.replace("_link", ""), DEFAULT_WIDTH_M)
    return DEFAULT_WIDTH_M


def road_risk(G, debris_utm: gpd.GeoDataFrame, utm, red_thr=25.0, yellow_thr=0.0) -> gpd.GeoDataFrame:
    """R = (Yol Tampon Alanı ∩ Enkaz Yayılım Alanı) / Toplam Yol Tampon Alanı × 100.
    Yüksek: R > red_thr, Orta: yellow_thr < R <= red_thr, Düşük: enkaz değmiyor.
    R bir risk göstergesidir; yolun fiziksel olarak kapandığının kanıtı değildir."""
    import osmnx as ox

    edges = ox.graph_to_gdfs(G, nodes=False).to_crs(utm)
    widths = edges["highway"].map(_width) if "highway" in edges else DEFAULT_WIDTH_M
    road_buf = gpd.GeoSeries([g.buffer(w / 2, cap_style="flat") for g, w in zip(edges.geometry, widths)],
                             index=edges.index, crs=utm)
    if len(debris_utm):
        debris = debris_utm.union_all()
        inter = road_buf.intersection(debris).area
    else:
        inter = 0.0
    edges["R"] = (inter / road_buf.area.clip(lower=1e-6) * 100).astype(float)
    edges["risk"] = np.where(edges["R"] > red_thr, "Yüksek", np.where(edges["R"] > yellow_thr, "Orta", "Düşük"))
    edges["width_m"] = widths
    return edges


def routes(edges: gpd.GeoDataFrame, orig_latlng, dest_latlng, penalty: float = 20.0) -> dict:
    """Normal en kısa rota ve güvenli rota (Dijkstra). Güvenli rotada Yüksek riskli yolların maliyeti `penalty` katına
    çıkar: başka yol varsa kaçınılır, yoksa rota yine bulunur ve kaç riskli yoldan geçtiği bildirilir.
    Noktalar en yakın yola izdüşürülür. Acil durum araçları için tek yön kısıtı yok sayılır (yönsüz graf)."""
    H = nx.MultiGraph()

    def add(u, v, geom, red):
        H.add_edge(u, v, geom=geom, red=red, length=geom.length, risk_cost=geom.length * (penalty if red else 1.0))

    red = (edges["risk"] == "Yüksek").tolist()
    for (u, v, _), g, r in zip(edges.index, edges.geometry, red):
        add(u, v, g, r)

    def snap(latlng, name):
        p = gpd.GeoSeries([Point(latlng[1], latlng[0])], crs=4326).to_crs(edges.crs).iloc[0]
        dist = edges.geometry.distance(p).to_numpy()
        i = int(np.argmax(dist <= dist.min() + 1e-3))  # çift yönlü yolun iki kaydından hep ilki
        (u, v, _), g = edges.index[i], edges.geometry.iloc[i]
        t = g.project(p)
        add(name, u, substring(g, 0, t), red[i])
        add(name, v, substring(g, t, g.length), red[i])
        return i, t

    (i, t0), (j, t1) = snap(orig_latlng, "o"), snap(dest_latlng, "d")
    if i == j:  # iki nokta aynı yolun üstünde
        add("o", "d", substring(edges.geometry.iloc[i], min(t0, t1), max(t0, t1)), red[i])
    start = edges.geometry.iloc[i].interpolate(t0)

    def path_info(weight):
        try:
            p = nx.shortest_path(H, "o", "d", weight=weight)
        except nx.NetworkXNoPath:
            return None
        used = [min(H[u][v].values(), key=lambda a: a[weight]) for u, v in zip(p[:-1], p[1:])]
        xy = [start.coords[0]]
        for a in used:  # yolun kendi eğrisi izlenir
            c = list(a["geom"].coords)
            xy += c if np.hypot(*np.subtract(c[0], xy[-1])) <= np.hypot(*np.subtract(c[-1], xy[-1])) else c[::-1]
        line = gpd.GeoSeries([LineString(xy)], crs=edges.crs).to_crs(4326).iloc[0]
        return {"coords": [(y, x) for x, y in line.coords], "length_m": float(sum(a["length"] for a in used)),
                "risky_edges": sum(a["red"] for a in used if a["length"] > 0)}

    return {"normal": path_info("length"), "safe": path_info("risk_cost")}


def closures_found(edges: gpd.GeoDataFrame, closures: list, tol_m: float = 8.0) -> int:
    """Gerçekte kapanan yolların ([lng, lat] çizgileri) kaçı, uzunluğunun en az yarısında, yüksek riskli bir yolla örtüşüyor."""
    from shapely.geometry import LineString

    lines = gpd.GeoSeries([LineString(c) for c in closures], crs=4326).to_crs(edges.crs)
    red = edges.geometry[edges["risk"] == "Yüksek"].buffer(tol_m).union_all()
    return int((lines.intersection(red).length >= lines.length / 2).sum())


def risk_summary(edges: gpd.GeoDataFrame) -> dict:
    length = edges.geometry.length
    return {r: float(length[edges["risk"] == r].sum() / max(length.sum(), 1e-6) * 100) for r in RISK_COLORS}
