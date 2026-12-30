#!/usr/bin/env python3

"""Update the SoCal snow analysis from NOAA NWM."""

from pathlib import Path
from datetime import datetime, timedelta, timezone
import subprocess
import tempfile
import sys
import re

import numpy as np
import requests

ROOT = Path.home() / "HeroDirt"

CACHE = (
    ROOT / "data/snow/processed/SoCal_snow_current.npz"
)

BASE_URL = (
    "https://nomads.ncep.noaa.gov/pub/data/nccf/"
    "com/nwm/prod/"
)

UPDATE_INTERVAL_H = 24

now = datetime.now(timezone.utc)

# Avoid downloading a new 128 MB file at every forecast update.
if CACHE.exists() and "--force" not in sys.argv:
    try:
        with np.load(CACHE) as d:
            t = datetime.fromisoformat(
                str(d["analysis_time"].item())
                .replace("Z", "+00:00")
            )

        age = (now - t).total_seconds() / 3600

        if 0 <= age < UPDATE_INTERVAL_H:
            print(f"Snow analysis is current ({age:.1f} h old).")
            sys.exit(0)

    except Exception as exc:
        print("Cannot read snow cache:", exc)

pattern = (
    r"nwm\.t\d{2}z\.analysis_assim"
    r"\.land\.tm00\.conus\.nc"
)

for day_offset in [0, 1]:

    day = now - timedelta(days=day_offset)

    url = (
        BASE_URL
        + f"nwm.{day:%Y%m%d}/analysis_assim/"
    )

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        files = sorted(
            set(re.findall(pattern, response.text)),
            reverse=True,
        )

    except requests.RequestException as exc:
        print("Cannot access NWM directory:", exc)
        continue

    for name in files[:3]:

        try:
            print("Downloading:", name)

            # Temporary raw file avoids accumulating large archives.
            with tempfile.TemporaryDirectory() as td:

                target = Path(td) / name

                with requests.get(
                    url + name,
                    stream=True,
                    timeout=(15, 120),
                ) as r:

                    r.raise_for_status()

                    with target.open("wb") as f:
                        for chunk in r.iter_content(
                            chunk_size=1024 * 1024
                        ):
                            f.write(chunk)

                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "src/get_snow.py"),
                        str(target),
                    ],
                    check=True,
                )

            print("Snow analysis updated successfully.")
            sys.exit(0)

        except Exception as exc:
            print("Snow analysis download failed:", exc)

print("WARNING: No new snow analysis available.")
print("Retaining previous processed snow data, if available.")

sys.exit(1)
