from pathlib import Path
import numpy as np
import xarray as xr
from climate_indices import spei, compute, indices

DATA_DIR = Path("data")
CRU_DIR = DATA_DIR / "cru"
SPEI_DIR = DATA_DIR / "SPEI"
SPEI_DIR.mkdir(parents=True, exist_ok=True)

CALIBRATION_START = 1961
CALIBRATION_END = 2020
DATA_START = 1901

Distribution = getattr(compute, "Distribution", None) or getattr(indices, "Distribution")
Periodicity = getattr(compute, "Periodicity", None) or getattr(indices, "Periodicity")


def calculate_and_save_spei(scale: int):
    pre_ds = xr.open_dataset(CRU_DIR / "pre_ethiopia.nc")
    pet_ds = xr.open_dataset(CRU_DIR / "pet_ethiopia.nc")

    pre = pre_ds["pre"].sortby("lat")
    pet = pet_ds["pet"].sortby("lat")

    pre, pet = xr.align(pre, pet, join="inner")

    # Convert CRU PET (mm/day) to mm/month
    pet_monthly = pet * pre.time.dt.days_in_month

    pre_arr = pre.transpose("time", "lat", "lon").values.astype(float)
    pet_arr = pet_monthly.transpose("time", "lat", "lon").values.astype(float)

    spei_arr = np.full_like(pre_arr, np.nan, dtype=float)
    nlat, nlon = pre_arr.shape[1], pre_arr.shape[2]
    valid_cells = 0
    first_error = None

    for i in range(nlat):
        for j in range(nlon):
            p_series = pre_arr[:, i, j]
            pet_series = pet_arr[:, i, j]

            valid_mask = (~np.isnan(p_series)) & (~np.isnan(pet_series))
            if valid_mask.sum() < 120:
                continue

            last_valid = np.where(valid_mask)[0][-1] + 1
            p_valid = p_series[:last_valid]
            pet_valid = pet_series[:last_valid]

            if np.isnan(p_valid).any() or np.isnan(pet_valid).any():
                continue

            try:
                vals = spei.spei(
                    precips_mm=p_valid,
                    pet_mm=pet_valid,
                    scale=scale,
                    distribution=Distribution.log_logistic,
                    periodicity=Periodicity.monthly,
                    calibration_start_year=CALIBRATION_START,
                    calibration_end_year=CALIBRATION_END,
                    data_start_year=DATA_START,
                )
                spei_arr[:last_valid, i, j] = vals
                valid_cells += 1
            except Exception as e:
                if first_error is None:
                    first_error = f"Cell ({i},{j}): {e}"

    print(f"SPEI-{scale}: valid cells = {valid_cells} / {nlat * nlon}")
    if first_error:
        print(f"First error for SPEI-{scale}: {first_error}")

    if valid_cells == 0:
        raise RuntimeError(
            f"No valid SPEI-{scale} cells calculated. First error: {first_error}"
        )

    end_year = int(pre.time.dt.year.max())
    out = xr.DataArray(
        spei_arr,
        coords={"time": pre.time, "lat": pre.lat, "lon": pre.lon},
        dims=("time", "lat", "lon"),
        name=f"spei{scale}",
    )

    out_path = SPEI_DIR / f"spei{scale}_Ethiopia_1901_{end_year}.nc"
    out.to_netcdf(
        out_path,
        encoding={f"spei{scale}": {"zlib": True, "complevel": 4}},
    )
    print(f"Saved: {out_path}")
    pre_ds.close()
    pet_ds.close()


if __name__ == "__main__":
    for scale in [3, 4, 6, 12]:
        calculate_and_save_spei(scale)
