#!/usr/bin/env python3

"""Process NWM snow analysis over the unified SoCal domain."""

from pathlib import Path
import sys
import numpy as np
from netCDF4 import Dataset, num2date
from pyproj import CRS, Transformer

from socal_display import Mosaic

ROOT = Path.home() / "HeroDirt"

SOURCE = Path(sys.argv[1])
OUT = ROOT / "data/snow/processed"
OUT.mkdir(parents=True, exist_ok=True)

# Unified SoCal display grid
display = Mosaic(forecast=True)

with Dataset(SOURCE) as ds:

    crs_wkt = ds["crs"].spatial_ref.split(";")[0]
    snow_crs = CRS.from_wkt(crs_wkt)

    transform = Transformer.from_crs(
        "EPSG:26911", snow_crs, always_xy=True
    )

    xmin, ymin, xmax, ymax = transform.transform_bounds(
        float(np.min(display.x)),
        float(np.min(display.y)),
        float(np.max(display.x)),
        float(np.max(display.y)),
        densify_pts=21,
    )

    # Add a buffer around the model domain
    pad = 2000

    x = np.asarray(ds["x"][:])
    y = np.asarray(ds["y"][:])

    ix = np.where(
        (x >= xmin - pad) & (x <= xmax + pad)
    )[0]

    iy = np.where(
        (y >= ymin - pad) & (y <= ymax + pad)
    )[0]

    if not len(ix) or not len(iy):
        raise RuntimeError("No overlap with SoCal domain.")

    xs = slice(ix[0], ix[-1] + 1)
    ys = slice(iy[0], iy[-1] + 1)

    depth_m = (
        ds["SNOWH"][0, ys, xs]
        .astype(np.float32)
        .filled(np.nan)
    )

    snow_fraction = (
        ds["FSNO"][0, ys, xs]
        .astype(np.float32)
        .filled(np.nan)
    )

    depth_in = depth_m / 0.0254

    analysis_time = num2date(
        ds["time"][0], ds["time"].units
    ).isoformat() + "Z"

tmp = OUT / ".SoCal_snow_current.tmp.npz"

np.savez_compressed(
    tmp,
    x=x[xs],
    y=y[ys],
    snow_depth_in=depth_in,
    snow_fraction=snow_fraction,
    crs_wkt=crs_wkt,
    analysis_time=analysis_time,
)

tmp.replace(OUT / "SoCal_snow_current.npz")

print("\nNWM SNOW ANALYSIS")
print("=================")
print("Analysis:", analysis_time)
print("Grid shape:", depth_in.shape)
print("Valid cells:", np.isfinite(depth_in).sum())
print("Cells with snow:", np.sum(depth_in > 0))
print("Cells with >1 inch:", np.sum(depth_in > 1))
print("Maximum depth (in):", np.nanmax(depth_in))
print("Saved:", OUT / "SoCal_snow_current.npz")
