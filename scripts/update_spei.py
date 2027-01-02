from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import shapely
from scipy.stats import norm

DATA_DIR = Path("data")
CRU_DIR = DATA_DIR / "cru"
SPEI_DIR = DATA_DIR / "SPEI"
SHAPEFILE = DATA_DIR / "shapefiles" / "Ethiopian_admin.shp"
SPEI_DIR.mkdir(parents=True, exist_ok=True)

CALIBRATION_START, CALIBRATION_END = 1961, 2020
NEW_LAT = np.linspace(3, 15, 241)    # 0.05 degree
NEW_LON = np.linspace(33, 48, 301)


def fit_spei(x, cal):
    """3-parameter log-logistic (L-moments), fitted on the calibration years."""
    out = np.full(x.shape, np.nan)
    s = np.sort(x[cal & np.isfinite(x)])
    n = s.size
    if n < 30:
        return out
    F = (np.arange(1, n + 1) - 0.35) / n
    w0, w1, w2 = [np.mean((1 - F) ** r * s) for r in range(3)]
    l2 = w0 - 2 * w1
    if l2 <= 0:
        return out
    k = -(w0 - 6 * w1 + 6 * w2) / l2
    if abs(k) < 1e-6:
        k = 1e-6
    a = l2 * np.sinc(k)
    xi = w0 - a * (1 - 1 / np.sinc(k)) / k
    ok = np.isfinite(x)
    y = -np.log(np.maximum(1 - k * (x[ok] - xi) / a, 1e-12)) / k
    out[ok] = norm.ppf(np.clip(1 / (1 + np.exp(-y)), 1e-6, 1 - 1e-6))
    return out


def calc_spei(D, scale):
    acc = D.rolling(time=scale, min_periods=scale).sum().transpose("time", "lat", "lon")
    values = acc.values
    month = acc.time.dt.month.values
    year = acc.time.dt.year.values
    cal = (year >= CALIBRATION_START) & (year <= CALIBRATION_END)

    result = np.full(values.shape, np.nan)
    for m in range(1, 13):
        t = month == m
        for i in range(values.shape[1]):
            for j in range(values.shape[2]):
                result[t, i, j] = fit_spei(values[t, i, j], cal[t])
    return acc.copy(data=result)


def main():
    pre = xr.open_dataset(CRU_DIR / "pre_ethiopia.nc")["pre"].sortby("lat").load()
    pet = xr.open_dataset(CRU_DIR / "pet_ethiopia.nc")["pet"].sortby("lat").load()
    pre, pet = xr.align(pre, pet, join="inner")
    D = pre - pet * pet.time.dt.days_in_month    # PET: mm/day to mm/month

    start, end = int(D.time.dt.year.min()), int(D.time.dt.year.max())

    # Mask for Ethiopia on the 0.05 degree grid
    shp = gpd.read_file(SHAPEFILE).to_crs("EPSG:4326")
    country = shapely.union_all(shp.geometry.values)
    lon2d, lat2d = np.meshgrid(NEW_LON, NEW_LAT)
    mask = xr.DataArray(shapely.contains_xy(country, lon2d, lat2d),
                        coords={"lat": NEW_LAT, "lon": NEW_LON}, dims=("lat", "lon"))

    national = {}
    for scale in [3, 4, 6, 12]:
        name = f"spei{scale}"
        spei = calc_spei(D, scale)
        if not np.isfinite(spei.values).any():
            raise RuntimeError(f"No valid {name} values calculated")

        fine = spei.interp(lat=NEW_LAT, lon=NEW_LON, kwargs={"fill_value": None})
        fine = fine.where(mask).rename(name)

        weights = np.cos(np.deg2rad(fine.lat))
        national[name] = fine.weighted(weights).mean(("lat", "lon")).to_pandas()

        path = SPEI_DIR / f"{name}_Ethiopia_{start}_{end}.nc"
        fine.to_netcdf(path, encoding={name: {
            "dtype": "int16", "scale_factor": 0.01, "_FillValue": -32768,
            "zlib": True, "complevel": 5, "shuffle": True}})
        print(f"Saved: {path}")

    pd.DataFrame(national).to_csv(DATA_DIR / "spei_national_mean.csv", index_label="time")


if __name__ == "__main__":
    main()
