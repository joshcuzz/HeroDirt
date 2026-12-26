"""Display-only mosaics of the existing Hero Dirt operational domains.

No interpolation, soil model or restart changes. All inputs are read-only.
The original 200 m EPSG:26911 cell centers must align exactly.
"""
from pathlib import Path
import json
import numpy as np

PROJECT_ROOT = Path.home() / "HeroDirt"
REGIONS = ("SanGabriels", "SantaMonica", "SantaBarbara")
DISPLAY_NAMES = ("San Gabriel Mountains", "Santa Monica Mountains", "Santa Barbara / Santa Ynez")
WEB_DIR = PROJECT_ROOT / "web_preview"
FORECAST_HOURS = (0, 24, 48, 72, 96, 120)

def region_root(region):
    return PROJECT_ROOT if region == "SanGabriels" else PROJECT_ROOT / "domains" / region

def read_npz(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing regional map input: {path}")
    return np.load(path, allow_pickle=False)

class Mosaic:
    def __init__(self, forecast=True):
        self.regions = []
        for name in REGIONS:
            root = region_root(name)
            S = read_npz(root / "static/model/HeroDirt_static_200m.npz")
            P = read_npz(root / "static/soils/HeroDirt_plasticity_200m.npz")
            C = read_npz(root / "output/current_v2_beta/HeroDirt_current_state.npz")
            F = read_npz(root / "output/forecast_v2_beta/HeroDirt_forecast_6hourly.npz") if forecast else None
            x, y = S["x"].astype(float), S["y"].astype(float)
            if int(S["epsg"]) != 26911 or float(S["resolution"]) != 200:
                raise ValueError(f"{name}: expected 200 m EPSG:26911 grid")
            if len(x)<2 or len(y)<2 or not np.allclose(np.diff(x),200,rtol=0,atol=1e-6) or not np.allclose(np.diff(y),-200,rtol=0,atol=1e-6):
                raise ValueError(f"{name}: unexpected grid orientation/spacing")
            for label, D in (("plasticity",P),("current",C),("forecast",F)):
                if D is None:
                    continue
                if not np.array_equal(D["x"],x) or not np.array_equal(D["y"],y):
                    raise ValueError(f"{name}: {label} grid mismatch")
                if "epsg" in D.files and int(D["epsg"]) != 26911:
                    raise ValueError(f"{name}: {label} CRS mismatch")
            clock = np.asarray(C["time"]).astype("datetime64[s]")[()]
            if np.isnat(clock):
                raise ValueError(f"{name}: invalid analysis time")
            phys = S["physics_valid"].astype(bool)
            pub = S["public_valid"].astype(bool)
            if phys.shape != (len(y),len(x)) or pub.shape != phys.shape or np.any(pub & ~phys):
                raise ValueError(f"{name}: invalid model masks")
            if not np.array_equal(C["public_valid"].astype(bool),pub):
                raise ValueError(f"{name}: current public mask mismatch")
            if F is not None and not np.array_equal(F["public_valid"].astype(bool),pub):
                raise ValueError(f"{name}: forecast public mask mismatch")
            self.regions.append(dict(name=name,root=root,S=S,P=P,C=C,F=F,x=x,y=y,clock=clock,phys=phys,pub=pub))
            print(f"{name}: analysis={clock}, public cells={pub.sum():,}")
        self.time = self.regions[0]["clock"]
        if any(r["clock"] != self.time for r in self.regions):
            raise RuntimeError("Analysis times differ. Update ALL regions to the same MRMS cutoff before building the unified map.")
        self.indices = {}
        if forecast:
            for hour in FORECAST_HOURS[1:]:
                target = self.time + np.timedelta64(hour,"h")
                chosen = []
                for r in self.regions:
                    times = r["F"]["time"].astype("datetime64[s]")
                    if not len(times) or np.any(np.isnat(times)) or np.any(np.diff(times)<=np.timedelta64(0,"s")):
                        raise ValueError(f'{r["name"]}: invalid forecast times')
                    k = int(np.argmin(abs(times-target)))
                    if abs(times[k]-target)>np.timedelta64(3,"h"):
                        raise ValueError(f'{r["name"]}: +{hour}h forecast unavailable')
                    chosen.append((times[k],k))
                if len({t for t,k in chosen}) != 1:
                    raise RuntimeError(f"+{hour}h valid times differ across regions")
                self.indices[hour] = chosen
        x0 = min(r["x"][0] for r in self.regions)
        y0 = max(r["y"][0] for r in self.regions)
        xmax = max(r["x"][-1] for r in self.regions)
        ymin = min(r["y"][-1] for r in self.regions)
        self.x = x0 + 200*np.arange(round((xmax-x0)/200)+1)
        self.y = y0 - 200*np.arange(round((y0-ymin)/200)+1)
        self.shape = (len(self.y),len(self.x))
        self.owner = np.full(self.shape,-1,np.int8)
        rank = np.zeros(self.shape,np.int8)
        for i,r in enumerate(self.regions):
            c = round((r["x"][0]-x0)/200); j = round((y0-r["y"][0])/200)
            if not np.array_equal(self.x[c:c+len(r["x"])],r["x"]) or not np.array_equal(self.y[j:j+len(r["y"])],r["y"]):
                raise ValueError(f'{r["name"]}: grid does not align exactly on common 200 m lattice')
            sl = (slice(j,j+len(r["y"])),slice(c,c+len(r["x"])))
            r["slice"] = sl
            # Prefer public cells, then physics cells; equal rank uses first region.
            quality = r["phys"].astype(np.int8) + r["pub"].astype(np.int8)
            take = quality > rank[sl]
            rank[sl][take] = quality[take]
            self.owner[sl][take] = i
        self.physics = rank>0
        self.public = rank==2
        print(f"Display grid {self.shape[1]} x {self.shape[0]}, public cells {self.public.sum():,}")

    def field(self, source, keys, indices=None, fill=np.nan, dtype=np.float32):
        out = np.full(self.shape,fill,dtype=dtype)
        for i,r in enumerate(self.regions):
            D = r[source]
            key = next((k for k in keys if k in D.files),None)
            if key is None:
                raise KeyError(f'{r["name"]}: missing {source} {keys}')
            A = D[key]
            if indices is not None:
                A = A[indices[i]]
            if A.shape != r["phys"].shape:
                raise ValueError(f'{r["name"]}: unexpected {key} shape {A.shape}')
            sl = r["slice"]
            mask = self.owner[sl]==i
            out[sl][mask] = A[mask]
        return out

    def state(self,hour):
        source = "C" if hour==0 else "F"
        chosen = None if hour==0 else self.indices[hour]
        valid = self.time if hour==0 else chosen[0][0]
        indices = None if chosen is None else [k for t,k in chosen]
        return (valid,self.field(source,["F"],indices),
                self.field(source,["score","hero_score"],indices),
                self.field(source,["condition","hero_class"],indices,fill=0,dtype=np.int8))

    def osm(self,areas=False):
        elements = {}
        for r in self.regions:
            name = r["name"]
            suffix = "trail_areas" if areas else "all_trails"
            path = r["root"] / "data/osm" / f"{name}_{suffix}_overpass.json"
            with path.open() as f:
                data=json.load(f)
            if not isinstance(data.get("elements"),list):
                raise ValueError(f"Invalid OSM cache {path}")
            for e in data["elements"]:
                key = (e.get("type"), e.get("id"))
                if None not in key:
                    elements.setdefault(key,e)
        return {"elements":list(elements.values())}
