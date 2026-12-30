"""Apply current snow conditions to Hero Dirt trail features."""

from pathlib import Path
import numpy as np
from datetime import datetime, timezone
from pyproj import Transformer

SNOW_FILE = (
    Path.home() / "HeroDirt/data/snow/processed"
    / "SoCal_snow_current.npz"
)

SNOW_COLOR = "#9254c7"
SNOW_THRESHOLD_IN = 1.0
MAX_SNOW_AGE_H = 48


def add_snow_to_features(features):

    if not SNOW_FILE.exists():
        print("Snow analysis unavailable.")
        return features

    with np.load(SNOW_FILE) as d:
        x = d["x"]
        y = d["y"]
        depth = d["snow_depth_in"]
        fraction = d["snow_fraction"]
        timestamp = str(d["analysis_time"].item())
        crs = str(d["crs_wkt"].item())

    try:
        analysis_dt = datetime.fromisoformat(
            timestamp.replace("Z", "+00:00")
        )

        age_h = (
            datetime.now(timezone.utc) - analysis_dt
        ).total_seconds() / 3600

        if not 0 <= age_h <= MAX_SNOW_AGE_H:
            print(f"Snow analysis expired ({age_h:.1f} h old).")
            return features

    except Exception as exc:
        print("Invalid snow analysis timestamp:", exc)
        return features

    project = Transformer.from_crs(
        "EPSG:4326", crs, always_xy=True
    )

    dx = x[1] - x[0]
    dy = y[1] - y[0]

    result = []

    for feature in features:

        coords = np.asarray(
            feature["geometry"]["coordinates"],
            dtype=float,
        )

        if len(coords) < 2:
            continue

        # Sample each line edge at its midpoint.
        mids = (coords[:-1] + coords[1:]) / 2.0

        xx, yy = project.transform(
            mids[:, 0], mids[:, 1]
        )

        cc = np.floor(
            (xx - x[0]) / dx + 0.5
        ).astype(int)

        rr = np.floor(
            (yy - y[0]) / dy + 0.5
        ).astype(int)

        keys = []

        for r, c in zip(rr, cc):

            if (
                0 <= r < len(y)
                and 0 <= c < len(x)
                and np.isfinite(depth[r, c])
            ):
                z = float(depth[r, c])

                f = (
                    float(fraction[r, c])
                    if np.isfinite(fraction[r, c])
                    else None
                )

                keys.append((z, f))
            else:
                keys.append((None, None))

        # Group consecutive edges with matching snow values.
        start = 0

        for end in range(1, len(keys) + 1):

            if end < len(keys):
                if keys[end] == keys[start]:
                    continue

            z, f = keys[start]

            props = dict(feature["properties"])

            props["underlying_condition"] = (
                props["local_condition"]
            )

            props["snow_depth_in"] = (
                round(z, 2) if z is not None else None
            )

            props["snow_cover_pct"] = (
                round(f * 100, 1)
                if f is not None else None
            )

            props["snow_analysis_time"] = timestamp

            if z is not None and z > SNOW_THRESHOLD_IN:
                props["local_condition"] = "Snow Covered"
                props["color"] = SNOW_COLOR

            result.append({
                "type": "Feature",
                "properties": props,
                "geometry": {
                    "type": "LineString",
                    "coordinates":
                        coords[start:end + 1].tolist(),
                },
            })

            start = end

    snowy = sum(
        f["properties"]["local_condition"] == "Snow Covered"
        for f in result
    )

    print(f"Snow-covered trail segments: {snowy:,}")
    print(f"Total segments after snow processing: {len(result):,}")

    return result
