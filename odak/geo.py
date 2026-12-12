"""GIS modülü (2209-A, Bölüm 2.4): hasar maskesi -> poligon -> enkaz tamponu -> OSM yol
tamponu ile kesişim -> R oranı -> risk sınıfı -> kırmızı yolları dışlayan güvenli rota.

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
from shapely.geometry import Polygon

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
def debris_zones(buildings: gpd.GeoDataFrame, utm, buf_damaged=3.0, buf_destroyed=7.5) -> gpd.GeoDataFrame:
    """Hasarsız: tampon yok. Hasarlı: 2–4 m. Yıkık: 5–10 m (varsayılan orta değerler)."""
    b = buildings[buildings["cls"] >= 2].to_crs(utm).copy()
    dist = b["cls"].map({2: buf_damaged, 3: buf_destroyed})
    b["geometry"] = [g.buffer(d) for g, d in zip(b.geometry, dist)]
    return b


def _cache_path(cache_dir, bounds, margin_m):
    key = hashlib.md5(json.dumps([round(v, 5) for v in bounds] + [margin_m]).encode()).hexdigest()[:12]
    return os.path.join(cache_dir, f"roads_{key}.graphml")


def load_roads(bounds_4326, cache_dir="data/cache", margin_m=150):
    """OSM sürülebilir yol ağı (OSMnx). Canlı demoda internet riski için graphml olarak önbelleğe alınır."""
    import osmnx as ox

    os.makedirs(cache_dir, exist_ok=True)
    ox.settings.cache_folder = os.path.join(cache_dir, "http")  # OSMnx HTTP önbelleği de burada
    path = _cache_path(cache_dir, bounds_4326, margin_m)
    if os.path.exists(path):
        return ox.load_graphml(path)
    w, s, e, n = bounds_4326
    dlat = margin_m / 111_320
    dlng = margin_m / (111_320 * max(np.cos(np.radians((s + n) / 2)), 1e-3))
    G = ox.graph_from_bbox((w - dlng, s - dlat, e + dlng, n + dlat), network_type="drive",
                           truncate_by_edge=True)
    ox.save_graphml(G, path)
    return G


def _width(hw) -> float:
    if isinstance(hw, list):
        return max(ROAD_WIDTH_M.get(h.replace("_link", ""), DEFAULT_WIDTH_M) for h in hw)
    if isinstance(hw, str):
        return ROAD_WIDTH_M.get(hw.replace("_link", ""), DEFAULT_WIDTH_M)
    return DEFAULT_WIDTH_M


def road_risk(G, debris_utm: gpd.GeoDataFrame, utm, red_thr=50.0, yellow_thr=20.0) -> gpd.GeoDataFrame:
    """R = (Yol Tampon Alanı ∩ Enkaz Yayılım Alanı) / Toplam Yol Tampon Alanı × 100.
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


def routes(G, edges: gpd.GeoDataFrame, orig_latlng, dest_latlng, ignore_oneway: bool = True) -> dict:
    """Normal en kısa rota ve Yüksek riskli (kırmızı) yollar geçici olarak çıkarılmış güvenli rota (Dijkstra).
    ignore_oneway: acil durum araçları için tek yön kısıtı yok sayılır (yönsüz graf)."""
    import osmnx as ox

    o = ox.distance.nearest_nodes(G, X=orig_latlng[1], Y=orig_latlng[0])
    d = ox.distance.nearest_nodes(G, X=dest_latlng[1], Y=dest_latlng[0])
    red = edges.index[edges["risk"] == "Yüksek"]
    G_safe = G.copy()
    G_safe.remove_edges_from([e for e in red if G_safe.has_edge(*e)])
    G_norm = G
    if ignore_oneway:
        G_norm, G_safe = G.to_undirected(), G_safe.to_undirected()

    def path_info(graph):
        try:
            p = nx.shortest_path(graph, o, d, weight="length")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        length = sum(min(dd.get("length", 0) for dd in graph.get_edge_data(u, v).values())
                     for u, v in zip(p[:-1], p[1:]))
        coords = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in p]
        return {"nodes": p, "coords": coords, "length_m": float(length)}

    normal = path_info(G_norm)
    safe = path_info(G_safe)
    if normal:
        red_pairs = {(u, v) for u, v, _ in red} | {(v, u) for u, v, _ in red}
        normal["risky_edges"] = int(sum((u, v) in red_pairs for u, v in zip(normal["nodes"][:-1], normal["nodes"][1:])))
    return {"normal": normal, "safe": safe, "removed_edges": int(len(red))}


def risk_summary(edges: gpd.GeoDataFrame) -> dict:
    length = edges.geometry.length
    return {r: float(length[edges["risk"] == r].sum() / max(length.sum(), 1e-6) * 100) for r in RISK_COLORS}
