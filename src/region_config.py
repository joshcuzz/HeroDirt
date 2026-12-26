from pathlib import Path
import os

PROJECT_ROOT = Path.home() / "HeroDirt"

REGIONS = {
    "SanGabriels": "San Gabriel Mountains",
    "SantaMonica": "Santa Monica Mountains",
    "SantaBarbara": "Santa Barbara / Santa Ynez Mountains",
}

REGION = os.environ.get("HERO_REGION", "SanGabriels")

if REGION not in REGIONS:
    raise ValueError(f"Unknown region: {REGION}")

REGION_NAME = REGIONS[REGION]

# Preserve existing San Gabriel directory structure
if REGION == "SanGabriels":
    ROOT = PROJECT_ROOT
else:
    ROOT = PROJECT_ROOT / "domains" / REGION

STATIC_DIR = ROOT / "static"

# Keep the original 10 m DEMs in one shared directory
SRC_DEM = (
    PROJECT_ROOT / "static" / "dem"
    / f"{REGION}_USGS10m.tif"
)

GRID_DIR = STATIC_DIR / "grid"

DEM_200M = GRID_DIR / f"{REGION}_DEM_200m_UTM11.tif"

GRID_FILE = GRID_DIR / "HeroDirt_grid_200m.npz"

DOMAIN_DIR = STATIC_DIR / "domain"

DOMAIN_FILE = DOMAIN_DIR / f"HeroDirt_{REGION}_domain.geojson"

TARGET_EPSG = 26911

RESOLUTION = 200.0
