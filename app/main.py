from __future__ import annotations

import io
import math
import os
import re
import tempfile
import time
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlparse, urlsplit, urlunsplit, parse_qsl, urlencode
import base64
import hashlib

import cv2
import gpxpy
import gpxpy.gpx
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
import osmnx as ox
import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Body
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

APP_DIR = os.path.dirname(__file__)
MAX_IMAGE_BYTES = 8 * 1024 * 1024
# Wikimedia asks API clients to identify themselves and provide a real contact.
# Set WIKIMEDIA_CONTACT in Render (email address or project URL) before public use.
WIKIMEDIA_CONTACT = os.getenv("WIKIMEDIA_CONTACT", "https://commons.wikimedia.org/wiki/Commons:API")
USER_AGENT = f"GPSArtPlanner/0.2 ({WIKIMEDIA_CONTACT})"
COMMONS_HEADERS = {
    "User-Agent": USER_AGENT,
    "Referer": "https://commons.wikimedia.org/",
    "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
}

app = FastAPI(title="GPS Art Planner", version="0.1.0")
app.mount("/static", StaticFiles(directory=os.path.join(APP_DIR, "static")), name="static")

# Graph cache: memory first, then Render's temporary filesystem. The filesystem
# cache survives ordinary requests but is not guaranteed to survive restarts/redeploys.
_graph_cache: dict[tuple[int, int, int], tuple[float, nx.MultiDiGraph]] = {}
GRAPH_CACHE_DIR = os.getenv("GRAPH_CACHE_DIR", "/tmp/gps-art-planner-graphs")
os.makedirs(GRAPH_CACHE_DIR, exist_ok=True)

# OSMnx appends /interpreter to these base URLs. kumi.systems is the former
# hostname of the Private.coffee instance, so do not list both as independent
# fallbacks. The NCHC hostname previously used here did not resolve.
_DEFAULT_OVERPASS_ENDPOINTS = [
    "https://maps.mail.ru/osm/tools/overpass/api",
    "https://overpass.private.coffee/api",
    "https://overpass-api.de/api",
]
OVERPASS_ENDPOINTS = [
    value.strip().rstrip("/")
    for value in os.getenv("OVERPASS_ENDPOINTS", ",".join(_DEFAULT_OVERPASS_ENDPOINTS)).split(",")
    if value.strip()
]
_overpass_lock = threading.Lock()

# Background route jobs avoid keeping a browser HTTP request open during slow Overpass queries.
_route_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="route")
_route_jobs: dict[str, dict[str, Any]] = {}
_route_jobs_lock = threading.Lock()

# Geocoding cache and lock. Photon is tried first because the public Nominatim
# endpoint may rate-limit or reject requests from shared cloud hosting IPs.
_geocode_cache: dict[str, tuple[float, tuple[float, float]]] = {}
_geocode_lock = threading.Lock()
_geocode_last_nominatim = 0.0
GEOCODER_USER_AGENT = os.getenv(
    "GEOCODER_USER_AGENT",
    "GPSArtPlanner/0.3 (community GPS art route planner)"
)
GEOCODER_HEADERS = {
    "User-Agent": GEOCODER_USER_AGENT,
    "Accept": "application/json",
}


def geocode_center(query: str) -> tuple[float, float]:
    """Resolve a place with Photon first, then Nominatim; accept explicit lat,lon.

    Returns (latitude, longitude). Results are cached in process memory for 7 days.
    """
    global _geocode_last_nominatim
    query = query.strip()[:160]
    if not query:
        raise ValueError("地域を入力してください")

    # Allow a precise coordinate pair to bypass third-party geocoding entirely.
    match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*[,， ]\s*(-?\d+(?:\.\d+)?)\s*", query)
    if match:
        lat, lon = float(match.group(1)), float(match.group(2))
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return lat, lon
        raise ValueError("緯度・経度の範囲が不正です")

    cache_key = query.casefold()
    cached = _geocode_cache.get(cache_key)
    if cached and time.time() - cached[0] < 7 * 24 * 3600:
        return cached[1]

    errors: list[str] = []
    with _geocode_lock:
        # Photon: no API key required. Prefer a Japanese result when available.
        try:
            response = requests.get(
                "https://photon.komoot.io/api/",
                params={"q": query, "limit": 5, "lang": "ja"},
                headers=GEOCODER_HEADERS,
                timeout=15,
            )
            response.raise_for_status()
            payload = response.json()
            features = (payload or {}).get("features") or []
            if features:
                japan_features = [
                    f for f in features
                    if str((f.get("properties") or {}).get("country", "")).lower() in ("japan", "日本")
                ]
                chosen = (japan_features or features)[0]
                coords = (chosen.get("geometry") or {}).get("coordinates") or []
                if len(coords) >= 2:
                    lon, lat = float(coords[0]), float(coords[1])
                    if -90 <= lat <= 90 and -180 <= lon <= 180:
                        result = (lat, lon)
                        _geocode_cache[cache_key] = (time.time(), result)
                        return result
            errors.append("Photon: 該当する場所が見つかりません")
        except Exception as e:
            errors.append(f"Photon: {type(e).__name__}: {str(e)[:240]}")

        # Open-Meteo geocoding is a second independent provider. It is best
        # suited to cities/towns and helps when Photon is unavailable. It does
        # not require an API key. Station-level queries may resolve to the city.
        try:
            response = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": query, "count": 10, "language": "ja", "format": "json"},
                headers=GEOCODER_HEADERS,
                timeout=12,
            )
            response.raise_for_status()
            payload = response.json()
            results = (payload or {}).get("results") or []
            if results:
                jp_results = [
                    item for item in results
                    if str(item.get("country_code", "")).upper() == "JP"
                    or str(item.get("country", "")).lower() in ("japan", "日本")
                ]
                chosen = (jp_results or results)[0]
                lat, lon = float(chosen["latitude"]), float(chosen["longitude"])
                if -90 <= lat <= 90 and -180 <= lon <= 180:
                    result = (lat, lon)
                    _geocode_cache[cache_key] = (time.time(), result)
                    return result
            errors.append("Open-Meteo: 該当する場所が見つかりません")
        except Exception as e:
            errors.append(f"Open-Meteo: {type(e).__name__}: {str(e)[:240]}")

        # Nominatim fallback. Respect its public-service usage policy by
        # serializing requests and keeping at least one second between calls.
        try:
            wait = 1.05 - (time.time() - _geocode_last_nominatim)
            if wait > 0:
                time.sleep(wait)
            response = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": query, "format": "jsonv2", "limit": 1, "accept-language": "ja"},
                headers=GEOCODER_HEADERS,
                timeout=15,
            )
            _geocode_last_nominatim = time.time()
            response.raise_for_status()
            results = response.json()
            if results:
                lat, lon = float(results[0]["lat"]), float(results[0]["lon"])
                if -90 <= lat <= 90 and -180 <= lon <= 180:
                    result = (lat, lon)
                    _geocode_cache[cache_key] = (time.time(), result)
                    return result
            errors.append("Nominatim: 該当する場所が見つかりません")
        except Exception as e:
            _geocode_last_nominatim = time.time()
            errors.append(f"Nominatim: {type(e).__name__}: {str(e)[:300]}")

    raise ValueError("場所を検索できませんでした。駅名・市町村名を変えるか、緯度,経度を直接入力してください。詳細: " + " | ".join(errors))


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    with open(os.path.join(APP_DIR, "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def commons_api(params: dict[str, Any]) -> dict[str, Any]:
    params.update({"action": "query", "format": "json", "origin": "*"})
    try:
        r = requests.get("https://commons.wikimedia.org/w/api.php", params=params,
                         headers=COMMONS_HEADERS, timeout=20)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        raise HTTPException(502, f"画像検索サービスに接続できません: {e}")


@app.get("/api/search-images")
def search_images(q: str = "", limit: int = 12) -> dict[str, Any]:
    q = q.strip()[:100]
    if not q:
        raise HTTPException(400, "検索語を入力してください")
    limit = max(1, min(limit, 20))

    # Do not append a broad OR expression such as
    # "(silhouette OR illustration OR icon OR vector)". Commons may then
    # rank generic matches highly and make different user keywords appear
    # to return almost identical results. Search the user's actual words.
    search_term = f"filetype:bitmap {q}"
    search_data = commons_api({
        "list": "search",
        "srsearch": search_term,
        "srnamespace": 6,
        "srwhat": "text",
        "srlimit": limit,
    })
    matches = (search_data.get("query") or {}).get("search") or []

    # Fallback to an unfiltered full-text search if the bitmap filter is too
    # restrictive for this term.
    if not matches:
        search_term = q
        search_data = commons_api({
            "list": "search",
            "srsearch": search_term,
            "srnamespace": 6,
            "srwhat": "text",
            "srlimit": limit,
        })
        matches = (search_data.get("query") or {}).get("search") or []

    titles = [item.get("title", "") for item in matches if item.get("title")]
    if not titles:
        return {"results": [], "query": q, "search_query": search_term,
                "source": "Wikimedia Commons"}

    # Fetch image URLs and license metadata separately. Keep the search API's
    # relevance order rather than relying on the order of query.pages.
    image_data = commons_api({
        "titles": "|".join(titles),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime",
        "iiurlwidth": 480,
    })
    pages = (image_data.get("query") or {}).get("pages") or {}
    pages_by_title = {page.get("title"): page for page in pages.values()}

    results = []
    for title in titles:
        page = pages_by_title.get(title)
        if not page:
            continue
        info = (page.get("imageinfo") or [{}])[0]
        mime = info.get("mime", "")
        if not mime.startswith("image/"):
            continue
        meta = info.get("extmetadata") or {}

        def meta_value(k: str) -> str:
            return str((meta.get(k) or {}).get("value", ""))[:500]

        thumb = info.get("thumburl") or info.get("url")
        original = info.get("url")
        if not thumb or not original:
            continue
        results.append({
            "title": title,
            "thumbnail": thumb,
            "url": original,
            "page": info.get("descriptionurl", ""),
            "license": meta_value("LicenseShortName") or "ライセンス情報なし",
            "artist": meta_value("Artist"),
            "credit": meta_value("Credit"),
        })

    return {"results": results, "query": q, "search_query": search_term,
            "source": "Wikimedia Commons"}


def decode_image(data: bytes) -> np.ndarray:
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "画像は8MB以下にしてください")
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image).convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image).convert("RGB")
        image.thumbnail((1200, 1200))
        arr = np.array(image)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        raise HTTPException(400, "画像を読み込めません。PNG/JPEGを使用してください")


def extract_contour(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract the largest external dark-object contour from a light background."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Otsu works well for black silhouette on white/light background.
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Remove tiny speckles while keeping the main subject.
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise HTTPException(422, "輪郭を抽出できません。背景が明るく、対象が濃い画像を選んでください")
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    h, w = gray.shape
    if area < (w * h * 0.001):
        raise HTTPException(422, "対象が小さすぎます。対象が大きく写った画像を選んでください")
    # Smooth and reduce the contour to a manageable number of points.
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, max(1.0, 0.0025 * perimeter), True).reshape(-1, 2)
    if len(approx) < 8:
        approx = contour.reshape(-1, 2)
    # Sample uniformly by distance along the closed outline.
    pts = approx.astype(np.float32)
    pts = np.vstack([pts, pts[0]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    total = cumulative[-1]
    n = int(np.clip(total / max(2.0, perimeter / 70), 24, 90))
    targets = np.linspace(0, total, n, endpoint=False)
    sampled = []
    for t in targets:
        idx = min(np.searchsorted(cumulative, t, side="right") - 1, len(seg) - 1)
        frac = (t - cumulative[idx]) / max(seg[idx], 1e-6)
        sampled.append(pts[idx] + frac * (pts[idx + 1] - pts[idx]))
    points = np.array(sampled, dtype=np.float32)
    # Normalize around center, keeping aspect ratio. y is inverted to north-positive later.
    points[:, 0] -= (w - 1) / 2
    points[:, 1] = (h - 1) / 2 - points[:, 1]
    max_extent = max(np.ptp(points[:, 0]), np.ptp(points[:, 1]), 1.0)
    points /= max_extent
    # Preview image: draw selected outer contour only.
    preview = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.drawContours(preview, [contour], -1, (20, 20, 20), 3)
    return points, preview


def image_to_shape(data: bytes) -> tuple[np.ndarray, bytes]:
    image = decode_image(data)
    points, preview = extract_contour(image)
    ok, encoded = cv2.imencode(".png", preview)
    if not ok:
        raise HTTPException(500, "プレビュー画像を生成できません")
    return points, encoded.tobytes()


@app.post("/api/shape/upload")
async def shape_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read(MAX_IMAGE_BYTES + 1)
    points, preview = image_to_shape(data)
    return {"points": points.tolist(), "preview": base64.b64encode(preview).decode("ascii")}


def clean_commons_url(url: str) -> str:
    """Remove tracking parameters; keep functional query parameters if any."""
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not k.lower().startswith("utm_")]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def download_commons_file(title: str) -> bytes:
    """Resolve a Commons file title via the API and download its thumbnail."""
    title = title.strip()
    if not title.startswith("File:") or len(title) > 300:
        raise HTTPException(400, "Wikimedia CommonsのFileタイトルが不正です")

    image_data = commons_api({
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url|mime",
        "iiurlwidth": 1200,
    })
    pages = (image_data.get("query") or {}).get("pages") or {}
    page = next(iter(pages.values()), {})
    info = (page.get("imageinfo") or [{}])[0]
    mime = info.get("mime", "")
    if not mime.startswith("image/"):
        raise HTTPException(415, "このファイル形式は画像として処理できません")

    # Prefer the API-generated thumbnail; fall back to the original file URL.
    candidates = [info.get("thumburl"), info.get("url")]
    last_error = None
    for candidate in candidates:
        if not candidate:
            continue
        parsed = urlparse(candidate)
        if parsed.scheme != "https" or parsed.hostname != "upload.wikimedia.org":
            continue
        candidate = clean_commons_url(candidate)
        try:
            with requests.get(candidate, headers=COMMONS_HEADERS, timeout=30, stream=True) as r:
                r.raise_for_status()
                data = r.raw.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(413, "画像は8MB以下にしてください")
            return data
        except requests.RequestException as e:
            last_error = e
            continue
    raise HTTPException(502, f"Wikimedia Commonsの画像を取得できませんでした: {last_error}")


@app.post("/api/shape/from-url")
def shape_from_url(title: str = Form(...)) -> dict[str, Any]:
    data = download_commons_file(title)
    points, preview = image_to_shape(data)
    return {"points": points.tolist(), "preview": base64.b64encode(preview).decode("ascii")}


def _graph_cache_path(key: tuple[int, int, int]) -> str:
    token = hashlib.sha1("_".join(map(str, key)).encode("ascii")).hexdigest()
    return os.path.join(GRAPH_CACHE_DIR, f"walk-{token}.graphml")


def get_graph(lat: float, lon: float, radius_m: int) -> nx.MultiDiGraph:
    key = (round(lat * 1000), round(lon * 1000), radius_m)
    cached = _graph_cache.get(key)
    if cached and time.time() - cached[0] < 24 * 3600:
        return cached[1]

    # Try the on-disk GraphML cache before contacting any public Overpass server.
    graph_path = _graph_cache_path(key)
    if os.path.isfile(graph_path):
        try:
            graph = ox.load_graphml(graph_path)
            if len(graph) > 0 and graph.number_of_edges() > 0:
                _graph_cache[key] = (time.time(), graph)
                return graph
        except Exception:
            try:
                os.remove(graph_path)
            except OSError:
                pass

    ox.settings.use_cache = True
    ox.settings.log_console = False
    ox.settings.requests_timeout = 180
    ox.settings.cache_folder = os.path.join(GRAPH_CACHE_DIR, "http-cache")
    os.makedirs(ox.settings.cache_folder, exist_ok=True)

    failures: list[str] = []
    # OSMnx settings are process-global. Serialize endpoint switching and graph
    # download so concurrent requests cannot change the endpoint mid-query.
    with _overpass_lock:
        for endpoint in OVERPASS_ENDPOINTS:
            try:
                ox.settings.overpass_url = endpoint
                graph = ox.graph.graph_from_point(
                    (lat, lon),
                    dist=radius_m,
                    dist_type="bbox",
                    network_type="walk",
                    simplify=True,
                    retain_all=False,
                )
                if graph is None or len(graph) == 0 or graph.number_of_edges() == 0:
                    raise RuntimeError("Overpass returned an empty walking network")

                # Save the parsed graph, not just the raw HTTP response. This makes
                # repeated route generation for the same area independent of Overpass.
                try:
                    ox.save_graphml(graph, filepath=graph_path)
                except Exception:
                    # A cache write failure must not invalidate a valid graph.
                    pass

                _graph_cache[key] = (time.time(), graph)
                while len(_graph_cache) > 3:
                    _graph_cache.pop(next(iter(_graph_cache)))
                return graph
            except Exception as e:
                message = str(e).replace("\n", " ")[:500]
                failures.append(f"{endpoint}: {type(e).__name__}: {message}")

    details = " | ".join(failures)
    raise HTTPException(
        502,
        "徒歩道路データを取得できませんでした。公開Overpassサーバー側の障害、またはRenderからの接続制限の可能性があります。"
        "少し時間をおいて再試行してください。既に取得済みの地域はキャッシュから利用できます。"
        f" 詳細: {details}",
    )


def prepare_walk_graph(G: nx.MultiDiGraph) -> nx.MultiGraph:
    """Make pedestrian routing tolerant of one-way artifacts in OSM data.

    OSMnx stores street networks as directed graphs. Most pedestrian paths are
    usable in both directions, but incomplete/incorrect oneway tagging can make
    an otherwise walkable loop appear disconnected. Route on an undirected copy
    and retain its largest connected component.
    """
    U = G.to_undirected(reciprocal=False)
    if U.number_of_nodes() == 0:
        raise HTTPException(422, "徒歩道路ネットワークが空です")
    components = list(nx.connected_components(U))
    if not components:
        raise HTTPException(422, "徒歩道路ネットワークに接続された道路がありません")
    largest = max(components, key=len)
    if len(largest) < 5:
        raise HTTPException(422, "この地域の徒歩道路ネットワークが小さすぎます")
    return U.subgraph(largest).copy()




def _outline_xy(shape: np.ndarray, scale_m: float, rotation_rad: float = 0.0) -> np.ndarray:
    """Scale and rotate a normalized outline in local east/north metres."""
    points = np.asarray(shape, dtype=np.float64)
    c, sn = math.cos(rotation_rad), math.sin(rotation_rad)
    rotation = np.array([[c, -sn], [sn, c]], dtype=np.float64)
    return (points @ rotation.T) * float(scale_m)


def _point_segment_distance(px: float, py: float, ax: float, ay: float,
                            bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _edge_midpoint_index(G: nx.MultiGraph, center_lat: float, center_lon: float):
    """Build a spatial index of road-edge midpoints in local metre coordinates."""
    m_per_lon = 111_320.0 * max(0.1, math.cos(math.radians(center_lat)))
    mids, pairs = [], []
    for u, v, key in G.edges(keys=True):
        x = ((float(G.nodes[u]["x"]) + float(G.nodes[v]["x"])) / 2 - center_lon) * m_per_lon
        y = ((float(G.nodes[u]["y"]) + float(G.nodes[v]["y"])) / 2 - center_lat) * 111_320.0
        mids.append((x, y))
        pairs.append((u, v, key))
    if not mids:
        raise ValueError("道路エッジがありません")
    return cKDTree(np.asarray(mids, dtype=np.float64)), np.asarray(mids), pairs


def _candidate_segment_fit(shape_xy: np.ndarray, edge_tree: cKDTree) -> dict[str, float]:
    """Evaluate every adjacent outline segment midpoint against nearby road edges."""
    closed = np.vstack([shape_xy, shape_xy[0]])
    # Sample each contour segment at 25%, 50%, and 75%, so long diagonal
    # segments are evaluated as segments rather than only at their midpoint.
    samples = np.concatenate([
        closed[:-1] * (1.0 - t) + closed[1:] * t
        for t in (0.25, 0.50, 0.75)
    ], axis=0)
    distances, _ = edge_tree.query(samples, k=1)
    return {
        "segment_mean_m": float(np.mean(distances)),
        "segment_p90_m": float(np.percentile(distances, 90)),
    }


def route_shape_deviation(G: nx.MultiGraph, nodes: list[int], outline_xy: np.ndarray,
                          center_lat: float, center_lon: float) -> dict[str, float]:
    m_per_lon = 111_320.0 * max(0.1, math.cos(math.radians(center_lat)))
    distances = []
    closed = np.vstack([outline_xy, outline_xy[0]])
    for node in nodes:
        x = (float(G.nodes[node]["x"]) - center_lon) * m_per_lon
        y = (float(G.nodes[node]["y"]) - center_lat) * 111_320.0
        distances.append(min(
            _point_segment_distance(x, y, *closed[i], *closed[i + 1])
            for i in range(len(closed) - 1)
        ))
    if not distances:
        return {"mean_m": float("inf"), "p90_m": float("inf")}
    return {"mean_m": float(np.mean(distances)), "p90_m": float(np.percentile(distances, 90))}




def _resample_closed_outline(shape: np.ndarray, count: int = 16) -> np.ndarray:
    """Resample a closed normalized outline at equal arc-length intervals."""
    points = np.asarray(shape, dtype=np.float64)
    closed = np.vstack([points, points[0]])
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    perimeter = float(cumulative[-1])
    if perimeter <= 1e-9:
        raise ValueError("輪郭の周長がゼロです")
    targets = np.linspace(0.0, perimeter, count, endpoint=False)
    sampled = []
    for distance in targets:
        idx = int(np.searchsorted(cumulative, distance, side="right") - 1)
        idx = min(idx, len(points) - 1)
        segment_len = float(lengths[idx])
        t = 0.0 if segment_len <= 1e-12 else (distance - cumulative[idx]) / segment_len
        sampled.append(closed[idx] * (1.0 - t) + closed[idx + 1] * t)
    return np.asarray(sampled, dtype=np.float64)


def route_for_scale(G: nx.MultiGraph, shape: np.ndarray, center_lat: float,
                    center_lon: float, scale_m: float,
                    rotation_rad: float = 0.0) -> tuple[list[int] | None, dict[str, Any]]:
    """Build a closed outline route; reusing road segments is allowed but penalized."""
    route_shape = _resample_closed_outline(shape, count=16)
    diag: dict[str, Any] = {
        "scale_m": round(float(scale_m), 1),
        "rotation_deg": round(math.degrees(rotation_rad), 1),
        "shape_points": int(len(shape)),
        "route_waypoints": int(len(route_shape)),
        "snapped_points": 0,
        "unique_nodes": 0,
        "status": "unknown",
    }
    m_per_lat = 111_320.0
    m_per_lon = 111_320.0 * max(0.1, math.cos(math.radians(center_lat)))
    target_xy = _outline_xy(route_shape, scale_m, rotation_rad)
    lons = center_lon + target_xy[:, 0] / m_per_lon
    lats = center_lat + target_xy[:, 1] / m_per_lat
    diag["outline_bbox"] = {
        "min_lat": round(float(np.min(lats)), 6), "max_lat": round(float(np.max(lats)), 6),
        "min_lon": round(float(np.min(lons)), 6), "max_lon": round(float(np.max(lons)), 6),
    }
    try:
        snapped = [int(n) for n in np.atleast_1d(
            ox.distance.nearest_nodes(G, X=lons.tolist(), Y=lats.tolist())
        ).tolist()]
        diag["snapped_points"] = len(snapped)
    except Exception as e:
        diag["status"] = "snap_exception"
        diag["exception"] = f"{type(e).__name__}: {str(e)[:250]}"
        return None, diag

    diag["unique_nodes"] = len(set(snapped))
    if len(set(snapped)) < 5:
        diag["status"] = "too_few_unique_snap_nodes"
        return None, diag

    def build_order(order: list[int]):
        # Count traversals by undirected endpoint pair. Reuse is legal, but its
        # cost rises so the router prefers fresh parallel streets when practical.
        edge_uses: dict[tuple[int, int], int] = {}
        full: list[int] = []
        for leg_index in range(len(order)):
            sample_i = order[leg_index]
            sample_j = order[(leg_index + 1) % len(order)]
            start_node = snapped[sample_i]
            end_node = snapped[sample_j]
            if start_node == end_node:
                continue

            seg_a = target_xy[sample_i]
            seg_b = target_xy[sample_j]

            def segment_weight(u: int, v: int, edge_data: dict) -> float:
                edge_items = edge_data.values() if edge_data and all(
                    isinstance(value, dict) for value in edge_data.values()
                ) else [edge_data]
                pair = (min(u, v), max(u, v))
                mx = ((float(G.nodes[u]["x"]) + float(G.nodes[v]["x"])) / 2 - center_lon) * m_per_lon
                my = ((float(G.nodes[u]["y"]) + float(G.nodes[v]["y"])) / 2 - center_lat) * m_per_lat
                deviation = _point_segment_distance(mx, my, *seg_a, *seg_b)
                # Reusing a street is not prohibited. The increasing penalty
                # discourages repeated traversals without making later legs impossible.
                reuse_penalty = edge_uses.get(pair, 0) * 18.0
                return min(
                    float(attrs.get("length", 1.0)) + 2.0 * deviation + reuse_penalty
                    for attrs in edge_items
                )

            try:
                part = nx.shortest_path(
                    G, start_node, end_node, weight=segment_weight, method="dijkstra"
                )
            except (nx.NetworkXNoPath, nx.NodeNotFound) as exc:
                return None, None, {
                    "status": "no_path",
                    "failed_leg": leg_index,
                    "used_edges": len(edge_uses),
                    "exception": f"{type(exc).__name__}: {str(exc)[:180]}",
                }

            for u, v in zip(part[:-1], part[1:]):
                pair = (min(u, v), max(u, v))
                edge_uses[pair] = edge_uses.get(pair, 0) + 1
            full.extend(part if not full else part[1:])

        if len(full) < 6 or full[0] != full[-1]:
            return None, None, {"status": "not_closed"}
        total_length = route_length(G, full)
        traversals = sum(edge_uses.values())
        repeated_traversals = traversals - len(edge_uses)
        deviation = route_shape_deviation(G, full, target_xy, center_lat, center_lon)
        # Shape fidelity dominates within the 32 traversal orders; repeats are
        # a soft penalty and route length is only a tie-breaker here.
        repeat_ratio = repeated_traversals / max(1, traversals)
        order_score = (
            deviation["mean_m"] + 0.30 * deviation["p90_m"]
            + scale_m * 0.08 * repeat_ratio
            + 0.0005 * total_length
        )
        return full, edge_uses, {
            "status": "ok", "total_length_m": total_length,
            "repeated_edge_traversals": repeated_traversals,
            "repeat_ratio": repeat_ratio,
            "shape_deviation_mean_m": deviation["mean_m"],
            "shape_deviation_p90_m": deviation["p90_m"],
            "order_score": order_score,
        }

    successful = []
    failures_by_status: dict[str, int] = {}
    attempts = 0
    waypoint_count = len(snapped)
    for direction in (1, -1):
        for offset in range(waypoint_count):
            order = [(offset + direction * i) % waypoint_count
                     for i in range(waypoint_count)]
            attempts += 1
            candidate, edge_uses, result = build_order(order)
            if candidate is not None:
                successful.append((result["order_score"], candidate, edge_uses, result))
            else:
                reason = result.get("status", "unknown")
                failures_by_status[reason] = failures_by_status.get(reason, 0) + 1

    diag["ordering_attempts"] = attempts
    diag["ordering_failures"] = failures_by_status
    if not successful:
        diag["status"] = "no_order_succeeded"
        return None, diag

    successful.sort(key=lambda item: item[0])
    _, full, edge_uses, result = successful[0]
    diag["successful_orderings"] = len(successful)
    diag["used_road_edges"] = len(edge_uses)
    diag["road_edge_traversals"] = sum(edge_uses.values())
    diag["repeated_edge_traversals"] = result["repeated_edge_traversals"]
    diag["repeat_ratio"] = round(float(result["repeat_ratio"]), 3)
    diag["shape_deviation_mean_m"] = round(float(result["shape_deviation_mean_m"]), 1)
    diag["shape_deviation_p90_m"] = round(float(result["shape_deviation_p90_m"]), 1)
    diag["route_nodes"] = len(full)
    diag["status"] = "ok"
    return full, diag


def route_length(G: nx.MultiGraph, nodes: list[int]) -> float:
    """Calculate total physical length of a node path in metres."""
    total = 0.0
    for u, v in zip(nodes[:-1], nodes[1:]):
        edges = G.get_edge_data(u, v) or {}
        if edges:
            total += min(float(data.get("length", 0.0)) for data in edges.values())
    return total


def route_coords(G: nx.MultiGraph, nodes: list[int]) -> list[tuple[float, float]]:
    """Convert graph node IDs to (latitude, longitude) coordinates."""
    return [
        (float(G.nodes[node]["y"]), float(G.nodes[node]["x"]))
        for node in nodes
    ]


def generate_route(
    center: str = Form(...),
    distance_km: float = Form(...),
    shape_data: str = Form(...),
) -> dict[str, Any]:
    """shape_data is compact JSON [[x,y], ...], normalized to roughly -0.5..0.5."""
    import json
    center = center.strip()[:160]
    if not center:
        raise HTTPException(400, "地域を入力してください")
    if not 2 <= distance_km <= 25:
        raise HTTPException(400, "距離は2～25kmで指定してください")
    try:
        arr = np.asarray(json.loads(shape_data), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2 or not 8 <= len(arr) <= 150:
            raise ValueError()
        if not np.isfinite(arr).all():
            raise ValueError()
    except Exception:
        raise HTTPException(400, "図形データが不正です。画像を選び直してください")
    try:
        center_lat, center_lon = geocode_center(center)
    except Exception as e:
        raise HTTPException(404, f"地域を検索できませんでした: {e}")

    target_m = distance_km * 1000
    # The normalized outline is scaled by its perimeter, not its bounding-box
    # width. Search 0.7x..1.3x of the requested walking distance and 32 angles.
    closed_arr = np.vstack([arr, arr[0]])
    normalized_perimeter = float(np.sum(np.linalg.norm(np.diff(closed_arr, axis=0), axis=1)))
    if normalized_perimeter <= 1e-6:
        raise HTTPException(400, "図形の輪郭長が不正です")
    ratios = tuple(round(v, 2) for v in np.arange(0.70, 1.301, 0.10))
    rotations = tuple(2.0 * math.pi * i / 32.0 for i in range(32))
    base_scale = target_m / normalized_perimeter
    max_scale = base_scale * max(ratios)
    # Fetch only a little beyond the largest rotated artwork's bounding radius.
    # The previous width-based margin fetched a much larger square than needed,
    # which is especially costly for 10km+ routes on small cloud instances.
    max_shape_radius = float(np.max(np.linalg.norm(arr, axis=1)))
    radius = int(max(2000, min(8000, math.ceil(max_scale * max_shape_radius + 550))))
    G_directed = get_graph(center_lat, center_lon, radius)
    G = prepare_walk_graph(G_directed)

    # Stage 1: cheaply rank all scale/rotation candidates by distance from each
    # contour segment midpoint to the nearest road-edge midpoint.
    edge_tree, _, _ = _edge_midpoint_index(G, center_lat, center_lon)
    pre_candidates = []
    scale_diagnostics: list[dict[str, Any]] = []
    for ratio in ratios:
        scale = base_scale * ratio
        for rotation in rotations:
            outline = _outline_xy(arr, scale, rotation)
            fit = _candidate_segment_fit(outline, edge_tree)
            pre_score = fit["segment_mean_m"] + 0.35 * fit["segment_p90_m"]
            pre_candidates.append((pre_score, ratio, rotation, scale, fit))
    pre_candidates.sort(key=lambda item: item[0])

    # Stage 2: run full graph routing only for the best-ranked candidates.
    # This bounds CPU cost while retaining the full 7 x 32 grid search.
    finalists = pre_candidates[:12]
    candidates = []
    failures: dict[str, int] = {}
    for pre_score, ratio, rotation, scale, fit in finalists:
        nodes, diag = route_for_scale(G, arr, center_lat, center_lon, scale, rotation)
        diag.update({
            "scale_ratio": ratio,
            "pre_score_m": round(float(pre_score), 1),
            "segment_mean_m": round(float(fit["segment_mean_m"]), 1),
            "segment_p90_m": round(float(fit["segment_p90_m"]), 1),
        })
        scale_diagnostics.append(diag)
        if nodes:
            length = route_length(G, nodes)
            diag["route_length_m"] = round(float(length), 1)
            distance_error = abs(length - target_m) / target_m
            shape_mean = float(diag.get("shape_deviation_mean_m", 1e9))
            shape_error = shape_mean / max(float(scale), 1.0)
            # Segment proximity is explicitly included, not just vertex proximity.
            segment_error = float(fit["segment_mean_m"]) / max(float(scale), 1.0)
            repeat_ratio = float(diag.get("repeat_ratio", 0.0))
            combined_score = (
                0.50 * shape_error
                + 0.30 * distance_error
                + 0.15 * segment_error
                + 0.05 * repeat_ratio
            )
            diag["distance_error_ratio"] = round(float(distance_error), 3)
            diag["shape_error_ratio"] = round(float(shape_error), 3)
            diag["segment_error_ratio"] = round(float(segment_error), 3)
            diag["repeat_ratio"] = round(float(repeat_ratio), 3)
            diag["combined_score"] = round(float(combined_score), 3)
            if length > 100:
                candidates.append((combined_score, distance_error, shape_mean,
                                   length, nodes, scale, rotation, fit))
                diag["status"] = "candidate"
            else:
                failures["too_short"] = failures.get("too_short", 0) + 1
                diag["status"] = "too_short"
        else:
            reason = str(diag.get("status", "unknown"))
            failures[reason] = failures.get(reason, 0) + 1

    if not candidates:
        graph_diagnostics = {
            "center": {"lat": round(float(center_lat), 6), "lon": round(float(center_lon), 6)},
            "target_distance_km": distance_km,
            "query_radius_m": radius,
            "graph_nodes": int(G.number_of_nodes()),
            "graph_edges": int(G.number_of_edges()),
            "graph_components_after_filter": 1,
            "shape_points": int(len(arr)),
            "failures": failures,
            "grid_candidates": len(pre_candidates),
            "full_route_trials": len(scale_diagnostics),
            "scale_trials": scale_diagnostics,
        }
        # JSON is embedded in the HTTP error detail so the existing frontend can show it.
        diagnostic_json = json.dumps(graph_diagnostics, ensure_ascii=False, separators=(",", ":"))
        raise HTTPException(
            422,
            "道路データは取得できましたが、輪郭ルートを生成できませんでした。"
            f" 診断情報: {diagnostic_json}",
        )
    candidates.sort(key=lambda x: x[0])
    combined_score, score, shape_mean, length, nodes, chosen_scale, chosen_rotation, chosen_fit = candidates[0]
    coords = route_coords(G, nodes)
    outline_xy = _outline_xy(arr, chosen_scale, chosen_rotation)
    m_per_lat = 111_320.0
    m_per_lon = 111_320.0 * max(0.1, math.cos(math.radians(center_lat)))
    outline_coords = [
        (float(center_lat + y / m_per_lat), float(center_lon + x / m_per_lon))
        for x, y in outline_xy
    ]
    shape_error_ratio = shape_mean / max(chosen_scale, 1.0)
    if score > 0.45:
        note = "生成距離が目標距離から大きく離れています。"
    elif shape_error_ratio > 0.30:
        note = "ルートは生成できましたが、元の図形からのずれが大きめです。地図上の重ね表示を確認してください。"
    else:
        note = "元の輪郭に近い道路を優先してルートを生成しました。実際に歩く前に通行条件を確認してください。"
    # Return coordinates for map; GPX is created on demand by the download endpoint.
    return {
        "coordinates": coords,
        "distance_km": round(length / 1000, 2),
        "target_km": distance_km,
        "point_count": len(coords),
        "note": note,
        "shape_scale_m": round(chosen_scale, 1),
        "shape_rotation_deg": round(math.degrees(chosen_rotation), 1),
        "distance_error_ratio": round(score, 3),
        "segment_fit_mean_m": round(float(chosen_fit["segment_mean_m"]), 1),
        "segment_fit_p90_m": round(float(chosen_fit["segment_p90_m"]), 1),
        "shape_deviation_mean_m": round(shape_mean, 1),
        "outline_coordinates": outline_coords,
        "combined_score": round(combined_score, 3),
    }



def _run_route_job(job_id: str, center: str, distance_km: float, shape_data: str) -> None:
    with _route_jobs_lock:
        _route_jobs[job_id] = {"status": "running", "created_at": time.time()}
    try:
        result = generate_route(center=center, distance_km=distance_km, shape_data=shape_data)
        with _route_jobs_lock:
            _route_jobs[job_id] = {"status": "completed", "result": result, "created_at": time.time()}
    except HTTPException as exc:
        with _route_jobs_lock:
            _route_jobs[job_id] = {
                "status": "failed", "http_status": exc.status_code,
                "error": exc.detail, "created_at": time.time(),
            }
    except Exception as exc:
        with _route_jobs_lock:
            _route_jobs[job_id] = {
                "status": "failed", "http_status": 500,
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                "created_at": time.time(),
            }


@app.post("/api/generate/start")
def start_generate_route(center: str = Form(...), distance_km: float = Form(...),
                         shape_data: str = Form(...)) -> dict[str, str]:
    job_id = uuid.uuid4().hex
    with _route_jobs_lock:
        cutoff = time.time() - 3600
        for old_id in list(_route_jobs):
            if _route_jobs[old_id].get("created_at", time.time()) < cutoff:
                _route_jobs.pop(old_id, None)
        _route_jobs[job_id] = {"status": "queued", "created_at": time.time()}
    _route_executor.submit(_run_route_job, job_id, center, distance_km, shape_data)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/generate/status/{job_id}")
def get_generate_status(job_id: str) -> dict[str, Any]:
    with _route_jobs_lock:
        job = _route_jobs.get(job_id)
        if not job:
            raise HTTPException(404, "計算ジョブが見つかりません。再度ルート生成してください。")
        return {key: value for key, value in job.items() if key != "created_at"}


@app.post("/api/download")
def download_gpx(payload: dict[str, Any] = Body(...)) -> Response:
    coords = payload.get("coordinates")
    if not isinstance(coords, list) or not 2 <= len(coords) <= 10000:
        raise HTTPException(400, "座標データが不正です")
    gpx = gpxpy.gpx.GPX()
    gpx.name = "GPS Art Route"
    gpx.description = "Generated GPS art route. Verify access and safety before walking."
    track = gpxpy.gpx.GPXTrack(name="GPS Art")
    segment = gpxpy.gpx.GPXTrackSegment()
    try:
        for item in coords:
            lat, lon = float(item[0]), float(item[1])
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError()
            segment.points.append(gpxpy.gpx.GPXTrackPoint(latitude=lat, longitude=lon))
    except Exception:
        raise HTTPException(400, "座標データが不正です")
    track.segments.append(segment)
    gpx.tracks.append(track)
    return Response(content=gpx.to_xml(), media_type="application/gpx+xml",
                    headers={"Content-Disposition": 'attachment; filename="gps-art-route.gpx"'})
