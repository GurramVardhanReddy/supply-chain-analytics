"""Download the two public datasets into data/raw/.

* UCI Online Retail II (CC BY 4.0): https://archive.ics.uci.edu/dataset/502/online+retail+ii
* USAID SCMS Delivery History (CC BY-ND 4.0). The official endpoint
  (data.usaid.gov/api/views/a3rc-nmf6) was offline in Dec 2026, so this pulls an
  unmodified public copy and checks it has the official 10,324 rows and 33 columns.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
UCI = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
SCMS = ("https://media.githubusercontent.com/media/pandey-rakshit/data-library/HEAD/"
        "FedEx/SCMS_Delivery_History_Dataset.csv")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    scms = RAW / "scms_delivery_history.csv"
    if not scms.exists():
        scms.write_bytes(urllib.request.urlopen(SCMS, timeout=120).read())
    d = pd.read_csv(scms)
    assert d.shape == (10324, 33), f"unexpected SCMS shape {d.shape}"
    xlsx = RAW / "online_retail_II.xlsx"
    if not xlsx.exists():
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(UCI, timeout=300).read()))
        z.extract("online_retail_II.xlsx", RAW)
    print("data ready in", RAW)


if __name__ == "__main__":
    main()
