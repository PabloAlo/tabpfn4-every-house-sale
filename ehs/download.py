"""Download the three public files into data/raw (or EHS_RAW).

    python -m ehs.download

- HM Land Registry Price Paid Data, complete file (~5.6 GB), Open Government Licence v3.0.
  The address fields are for personal or non-commercial use (Royal Mail and OS terms);
  this project uses them only to tell one home from another and publishes none of them.
- OS Code-Point Open (postcode centroids, ~15 MB), Open Government Licence v3.0.
- UK House Price Index, full file, Open Government Licence v3.0.

The register is updated every month, so a later download gives a few more sales; the build
script fixes the test period and the pool by date, and `results/` keeps the run records of the
version used here (sha256 in data/raw/SHA256SUMS after a download).
"""
from __future__ import annotations

import hashlib
import shutil
import urllib.request

from .config import RAW_DIR

FILES = {
    "pp-complete.csv":
        "http://prod1.publicdata.landregistry.gov.uk.s3-website-eu-west-1.amazonaws.com/pp-complete.csv",
    "codepo_gb.zip":
        "https://api.os.uk/downloads/v1/products/CodePointOpen/downloads?area=GB&format=CSV&redirect",
    "UK-HPI-full-file-2026-09.csv":
        "https://publicdata.landregistry.gov.uk/market-trend-data/house-price-index-data/"
        "UK-HPI-full-file-2026-09.csv",
}
# The versions used for the results in this repository (downloaded 2026-12-05).
SHA256 = {
    "pp-complete.csv": "2c3990e4d4dce1c7c30e5b841be8add84b60b893046691c09457e234ae6bc657",
    "codepo_gb.zip": "2b1718d5f63d4eabb44c61c7b801586908f0cc7cf820844affa97ed2ce4c439a",
    "UK-HPI-full-file-2026-09.csv": "bce65a8a366038b1568affc7f94819e491d31a5faeebf280941d6cbb5ddf2dc9",
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, url in FILES.items():
        path = RAW_DIR / name
        if not path.exists():
            print(f"downloading {name} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "every-house-sale (research)"})
            with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
        digest = sha256(path)
        same = "same file as the results" if digest == SHA256[name] else "a newer version than the results"
        print(f"{name}: {path.stat().st_size:,} bytes, {same}")
        lines.append(f"{digest}  {name}")
    (RAW_DIR / "SHA256SUMS").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
