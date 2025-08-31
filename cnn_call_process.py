import os, json, numpy as np, torch, pandas as pd
from math import inf

#
# Robust, lazy-loading utilities for model, stats, and cache
#

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

_MODEL = None
_DEVICE = None
_MEAN = None
_STD = None
_CACHE = None
_CITIES = None
_CENTERS_MAT = None
_LAT_AXIS = None
_LON_AXIS = None
_PATCHES = None


def _pick_existing(paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def _get_device():
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _DEVICE


def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    model_path = _pick_existing([
        os.environ.get("MODEL_PATH"),
        os.path.join(BASE_DIR, "energy_grid_best_unseen.ts"),
        os.path.join(BASE_DIR, "energy_grid_best_unseen (1).ts"),
        os.path.join(BASE_DIR, "energy_grid_min_loss.torchscript"),
        os.path.join(BASE_DIR, "model.ts"),
        os.path.join(BASE_DIR, "model.pt"),
    ])
    if not model_path:
        raise FileNotFoundError(
            "TorchScript model not found. Set MODEL_PATH env var or place a model file in the project directory."
        )

    device = _get_device()
    _MODEL = torch.jit.load(model_path, map_location=device).eval().to(device)
    return _MODEL


def _load_stats():
    global _MEAN, _STD
    if _MEAN is not None and _STD is not None:
        return _MEAN, _STD

    stats_path = os.environ.get("STATS_PATH", os.path.join(BASE_DIR, "weather_grid_norm_stats.json"))
    stats = {}
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            stats = json.load(f)

    if "mean" in stats and "std" in stats:
        _MEAN = torch.tensor(stats["mean"], dtype=torch.float32).view(3, 1, 1)
        _STD = torch.tensor(stats["std"], dtype=torch.float32).view(3, 1, 1)
    else:
        # Per-patch anomaly or no global z-score: identity normalization
        _MEAN = torch.zeros(3, 1, 1)
        _STD = torch.ones(3, 1, 1)
    return _MEAN, _STD


def _load_cache():
    global _CACHE, _CITIES, _CENTERS_MAT, _LAT_AXIS, _LON_AXIS, _PATCHES
    if _CACHE is not None:
        return _CACHE

    cache_path = os.environ.get("CACHE_PATH", os.path.join(BASE_DIR, "patch_cache.pt"))
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            "Patch cache file 'patch_cache.pt' not found. Set CACHE_PATH or place it in the project directory."
        )

    _CACHE = torch.load(cache_path, map_location="cpu")

    meta = _CACHE.get("meta", {})
    _PATCHES = _CACHE.get("patch", {})

    # Optional axes (not required if centers provided)
    _LAT_AXIS = meta.get("lat_axis")
    _LON_AXIS = meta.get("lon_axis")

    # Determine city centers
    if "centers" in meta:
        city_center = meta["centers"]
    elif _LAT_AXIS is not None and _LON_AXIS is not None:
        city_center = {
            city: (float(np.mean(_LAT_AXIS[city])), float(np.mean(_LON_AXIS[city])))
            for city in _PATCHES.keys()
        }
    else:
        # Fallback: use a dummy center so we can proceed with inference/testing
        city_center = {city: (0.0, 0.0) for city in _PATCHES.keys()}

    _CITIES = list(_PATCHES.keys())
    _CENTERS_MAT = np.array([city_center[c] for c in _CITIES], dtype=np.float32)  # [C,2]
    return _CACHE

def _nearest_city(lat: float, lon: float) -> str:
    _load_cache()
    v = np.array([lat, lon], dtype=np.float32)
    d2 = np.sum((_CENTERS_MAT - v) ** 2, axis=1)
    return _CITIES[int(np.argmin(d2))]

# --- fetch a cached [3,14,14] tensor for nearest city/date ---
def fetch_patch_tensor(center_lat: float, center_lon: float, date: str) -> torch.Tensor:
    _load_cache()
    city = _nearest_city(center_lat, center_lon)
    day  = pd.to_datetime(date).date().isoformat()
    try:
        X = _PATCHES[city][day]      # Tensor shape [3,14,14]
    except KeyError as e:
        raise KeyError(f"No cached patch for city='{city}', date='{day}'.") from e
    # Ensure float32 tensor on CPU
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(X)
    return X.to(dtype=torch.float32)

def build_input_tensor(center_lat: float, center_lon: float, date: str) -> torch.Tensor:
    X = fetch_patch_tensor(center_lat, center_lon, date)   # [3,14,14]
    # If you trained with global z-score:
    mean, std = _load_stats()
    X = (X - mean) / std
    return X

def score_grid(center_lat: float, center_lon: float, date: str,
               out_size=25, out_step_deg=0.1):
    """
    For each grid point, we map to the nearest city center and use its cached patch for 'date'.
    NOTE: if your city centers are sparse relative to out_step_deg, many cells will hit the same city.
    """
    half = (out_size - 1) / 2.0
    offsets = (np.arange(out_size, dtype=np.float32) - half) * out_step_deg
    lats = center_lat + offsets[::-1]   # north→south (descending)
    lons = center_lon + offsets         # west→east (ascending)

    # Build batch of patches
    batch = []
    for lat in lats:
        for lon in lons:
            X = build_input_tensor(float(lat), float(lon), date)
            batch.append(X.unsqueeze(0))

    device = _get_device()
    Xb = torch.cat(batch, dim=0).to(device)   # [N,3,14,14], N = out_size**2

    with torch.no_grad():
        model = _load_model()
        yhat = model(Xb).squeeze(1).cpu().numpy()  # [N]
    heat = yhat.reshape(out_size, out_size)

    # top-3 cells
    flat = heat.reshape(-1)
    top_idx = np.argpartition(-flat, 3)[:3]
    top_idx = top_idx[np.argsort(-flat[top_idx])]
    top3 = []
    for k in top_idx:
        r, c = divmod(int(k), out_size)
        top3.append({"lat": float(lats[r]), "lon": float(lons[c]), "value": float(heat[r, c])})
    return heat, top3

# ---------- example JSON → inference ----------
def handle_request(req: dict):
    center = req["center"]; date = req["date"]
    grid   = req.get("grid", {})
    size   = int(grid.get("size", 25))
    step   = float(grid.get("step_deg", 0.1))
    heat, top3 = score_grid(center["lat"], center["lon"], date, out_size=size, out_step_deg=step)
    return {"top3": top3, "heatmap": heat.tolist()}

# ---------- discovery utilities ----------
def list_available_dates(max_items: int | None = None) -> list[str]:
    """Return sorted unique ISO dates available in the cache.

    If max_items is provided, return only the first max_items dates.
    """
    _load_cache()
    all_dates = set()
    for city in _PATCHES.keys():
        all_dates.update(_PATCHES[city].keys())
    dates = sorted(all_dates)
    if max_items is not None:
        return dates[: int(max_items)]
    return dates

def date_range() -> dict:
    """Return a small summary: min_date, max_date, count."""
    dates = list_available_dates()
    if not dates:
        return {"count": 0, "min_date": None, "max_date": None}
    return {"count": len(dates), "min_date": dates[0], "max_date": dates[-1]}
