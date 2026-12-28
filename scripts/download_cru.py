import gzip
import shutil
from pathlib import Path

import requests
import xarray as xr

# Direct base URL for the known CRU TS 4.10 release
BASE_URL = "https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/cruts.2604091129.v4.10/"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}


def download_and_crop_ethiopia(var: str, out_dir: Path = Path("data/cru")) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Known full-period file for CRU TS 4.10 (1901-2025)
    filename = f"cru_ts4.10.1901.2025.{var}.dat.nc.gz"
    url = f"{BASE_URL}{var}/{filename}"

    gz_path = out_dir / filename
    nc_path = out_dir / filename.replace(".gz", "")

    print(f"Downloading {var} from {url} ...")
    with requests.get(url, headers=HEADERS, stream=True, timeout=1800) as r:
        r.raise_for_status()
        with open(gz_path, "wb") as f:
            shutil.copyfileobj(r.raw, f)

    print(f"Decompressing {gz_path} ...")
    with gzip.open(gz_path, "rb") as fin, open(nc_path, "wb") as fout:
        shutil.copyfileobj(fin, fout)

    # Crop to Ethiopia (lat 3-15N, lon 33-48E)
    ds = xr.open_dataset(nc_path)
    data = ds[var].sortby("lat").sel(lat=slice(3, 15), lon=slice(33, 48))

    out_path = out_dir / f"{var}_ethiopia.nc"
    data.to_netcdf(out_path, encoding={var: {"zlib": True, "complevel": 4}})
    ds.close()

    # Clean up large global files
    gz_path.unlink(missing_ok=True)
    nc_path.unlink(missing_ok=True)
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    download_and_crop_ethiopia("pre")
    download_and_crop_ethiopia("pet")

    
   
    
    

