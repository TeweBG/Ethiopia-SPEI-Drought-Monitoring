import gzip
import re
import shutil
from pathlib import Path
from urllib.parse import urljoin

import requests
import xarray as xr

HRG_BASE = "https://crudata.uea.ac.uk/cru/data/hrg/"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}


def get_text(url):
    r = requests.get(url, headers=HEADERS, timeout=90)
    r.raise_for_status()
    return r.text


def extract_hrefs(html):
    return re.findall(r'href=["\']([^"\']+)["\']', html, flags=re.IGNORECASE)


def find_latest_cru_urls():
    # 1. Latest cru_ts_X.Y folder
    html = get_text(HRG_BASE)
    versions = re.findall(r"cru_ts_(\d+\.\d+)/", html)
    if not versions:
        raise RuntimeError("Could not find cru_ts version folders.")

    version_num = max(
        set(versions),
        key=lambda v: tuple(int(x) for x in v.split("."))
    )
    version_folder = f"cru_ts_{version_num}"
    version_url = urljoin(HRG_BASE, f"{version_folder}/")
    print("Latest CRU version:", version_num)

    # 2. Latest cruts.* release folder (no trailing slash required)
    html_v = get_text(version_url)
    releases = [
        h for h in extract_hrefs(html_v)
        if h.startswith("cruts.") and f"v{version_num}" in h
    ]
    if not releases:
        raise RuntimeError("Could not find release folder.")

    latest_release = sorted(releases)[-1].rstrip("/")
    release_url = urljoin(version_url, f"{latest_release}/")
    print("Latest release:", latest_release)

    # 3. Full-period .dat.nc.gz for pre and pet
    urls = {}
    for var in ["pre", "pet"]:
        var_url = urljoin(release_url, f"{var}/")
        html_var = get_text(var_url)
        files = [
            h for h in extract_hrefs(html_var)
            if h.startswith(f"cru_ts{version_num}.")
            and f".{var}.dat.nc.gz" in h
        ]
        if not files:
            raise RuntimeError(f"No .dat.nc.gz file found for {var}")

        full_span = [f for f in files if ".1901." in f]
        chosen = sorted(full_span or files)[-1]
        urls[var] = urljoin(var_url, chosen)
        print(f"Selected {var}:", chosen)

    return version_num, urls


def download_and_crop_ethiopia(var, url, out_dir=Path("data/cru")):
    out_dir.mkdir(parents=True, exist_ok=True)
    gz_path = out_dir / Path(url).name
    nc_path = out_dir / Path(url).name.replace(".gz", "")

    print(f"Downloading {url} ...")
    with requests.get(url, headers=HEADERS, stream=True, timeout=1800) as r:
        r.raise_for_status()
        with open(gz_path, "wb") as f:
            shutil.copyfileobj(r.raw, f)

    print(f"Decompressing {gz_path} ...")
    with gzip.open(gz_path, "rb") as fin, open(nc_path, "wb") as fout:
        shutil.copyfileobj(fin, fout)

    ds = xr.open_dataset(nc_path)
    data = ds[var].sortby("lat").sel(lat=slice(3, 15), lon=slice(33, 48))
    out_path = out_dir / f"{var}_ethiopia.nc"
    data.to_netcdf(out_path, encoding={var: {"zlib": True, "complevel": 4}})
    ds.close()

    gz_path.unlink(missing_ok=True)
    nc_path.unlink(missing_ok=True)
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    version, file_urls = find_latest_cru_urls()
    print(f"Using CRU TS version {version}")
    download_and_crop_ethiopia("pre", file_urls["pre"])
    download_and_crop_ethiopia("pet", file_urls["pet"])
