import gzip
import re
import shutil
from pathlib import Path
import requests
import xarray as xr

HRG_BASE = "https://crudata.uea.ac.uk/cru/data/hrg/"


def find_latest_cru_urls():
    # 1. Find latest version folder (e.g., cru_ts_4.10 -> cru_ts_4.11)
    html = requests.get(HRG_BASE, timeout=60).text
    versions = re.findall(r"(cru_ts_\d+\.\d+)/", html)
    if not versions:
        raise RuntimeError("Could not find any CRU TS version folder.")

    latest_version_folder = max(
        set(versions),
        key=lambda v: tuple(int(x) for x in v.replace("cru_ts_", "").split("."))
    )
    version_num = latest_version_folder.replace("cru_ts_", "")
    version_url = f"{HRG_BASE}{latest_version_folder}/"
    print("Latest CRU version folder:", latest_version_folder)

    # 2. Find latest timestamp release folder
    html_v = requests.get(version_url, timeout=60).text
    releases = re.findall(rf"(cruts\.\d+\.v{re.escape(version_num)})/", html_v)
    if not releases:
        raise RuntimeError("Could not find release folder.")

    latest_release = sorted(releases)[-1]
    release_url = f"{version_url}{latest_release}/"
    print("Latest release folder:", latest_release)

    # 3. Find full-span NetCDF file for pre and pet
    urls = {}
    for var in ["pre", "pet"]:
        var_url = f"{release_url}{var}/"
        html_var = requests.get(var_url, timeout=60).text
        files = re.findall(
            rf"(cru_ts{re.escape(version_num)}\.\d{{4}}\.\d{{4}}\.{var}\.dat\.nc\.gz)",
            html_var
        )
        if not files:
            raise RuntimeError(f"No full-period file found for {var}")

        full_span = [f for f in files if f.startswith(f"cru_ts{version_num}.1901.")]
        chosen = sorted(full_span or files)[-1]
        urls[var] = var_url + chosen
        print(f"Selected {var} file:", chosen)

    return version_num, urls


def download_and_crop_ethiopia(var, url, out_dir=Path("data/cru")):
    out_dir.mkdir(parents=True, exist_ok=True)
    gz_path = out_dir / Path(url).name
    nc_path = out_dir / Path(url).name.replace(".gz", "")

    print(f"Downloading {url} ...")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(gz_path, "wb") as f:
            shutil.copyfileobj(r.raw, f)

    print(f"Decompressing {gz_path} ...")
    with gzip.open(gz_path, "rb") as fin, open(nc_path, "wb") as fout:
        shutil.copyfileobj(fin, fout)

    # Crop to Ethiopia: lat 3-15N, lon 33-48E
    ds = xr.open_dataset(nc_path)
    eth = ds[var].sel(lat=slice(3, 15), lon=slice(33, 48)).sortby("lat")
    out_path = out_dir / f"{var}_ethiopia.nc"
    eth.to_netcdf(out_path, encoding={var: {"zlib": True, "complevel": 4}})
    ds.close()

    # Remove huge global files
    gz_path.unlink(missing_ok=True)
    nc_path.unlink(missing_ok=True)
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    version, file_urls = find_latest_cru_urls()
    print(f"Using CRU TS version {version}")
    download_and_crop_ethiopia("pre", file_urls["pre"])
    download_and_crop_ethiopia("pet", file_urls["pet"])
