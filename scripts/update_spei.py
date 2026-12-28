from pathlib import Path
import numpy as np
import xarray as xr
from climate_indices import spei, indices, compute

DATA_DIR = Path("data")
CRU_DIR = DATA_DIR / "cru"
SPEI_DIR = DATA_DIR / "SPEI"
SPEI_DIR.mkdir(parents=True, exist_ok=True)

CALIBRATION_START = 1961
CALIBRATION_END = 2020
DATA_START = 1901


def calculate_and_save_spei(scale: int):
    pre_ds = xr.open_dataset(CRU_DIR / "pre_ethiopia.nc")
    pet_ds = xr.open_dataset(CRU_DIR / "pet_ethiopia.nc")

    pre = pre_ds["pre"]
    pet = pet_ds["pet"]

    # Align time and grid
    pre, pet = xr.align(pre, pet, join="inner")
    pre = pre.sortby("lat")
    pet = pet.sortby("lat")

    # CRU PET is in mm/day -> convert to mm/month
    days_in_month = pre.time.dt.days_in_month
    pet_monthly = pet * days_in_month

    # Ensure numeric arrays in time, lat, lon order
    pre_arr = pre.transpose("time", "lat", "lon").values
    pet_arr = pet_monthly.transpose("time", "lat", "lon").values

    # climate_indices expects time first, then spatial dims
    spei_arr = np.empty_like(pre_arr, dtype=float)

    nlat, nlon = pre_arr.shape[1], pre_arr.shape[2]
    for i in range(nlat):
        for j in range(nlon):
            p_series = pre_arr[:, i, j]
            pet_series = pet_arr[:, i, j]
            if np.all(np.isnan(p_series)) or np.all(np.isnan(pet_series)):
                spei_arr[:, i, j] = np.nan
                continue
            spei_arr[:, i, j] = spei.spei(
                precips_mm=p_series,
                pet_mm=pet_series,
                scale=scale,
                distribution=indices.Distribution.log_logistic,
                periodicity=compute.Periodicity.monthly,
                calibration_start_year=CALIBRATION_START,
                calibration_end_year=CALIBRATION_END,
                data_start_year=DATA_START,
            )

    end_year = int(pre.time.dt.year.max())
    out = xr.DataArray(
        spei_arr,
        coords={"time": pre.time, "lat": pre.lat, "lon": pre.lon},
        dims=("time", "lat", "lon"),
        name=f"spei{scale}",
    )
    out = out.rio.write_crs("EPSG:4326") if hasattr(out, "rio") else out

    out_path = SPEI_DIR / f"spei{scale}_Ethiopia_1901_{end_year}.nc"
    out.to_netcdf(
        out_path,
        encoding={f"spei{scale}": {"zlib": True, "complevel": 4}},
    )
    print(f"Saved {out_path}")
    pre_ds.close()
    pet_ds.close()


if __name__ == "__main__":
    for scale in [3, 4, 6, 12]:
        calculate_and_save_spei(scale)
