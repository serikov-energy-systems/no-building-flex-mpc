"""Download the open data into data/raw (about 70 MB) and the NO3 day-ahead prices (needs an ENTSO-E token)."""
import io
import os
import urllib.request
import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
EPW = ("https://climate.onebuilding.org/WMO_Region_6_Europe/NOR_Norway/TD_Trondelag/"
       "NOR_TD_Trondheim-Voll.012570_TMYx.2011-2025.zip")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def measurements():
    (RAW / "suswood").mkdir(parents=True, exist_ok=True)
    meta = json.loads(get("https://data.mendeley.com/public-api/datasets/8b7xwh2366"))
    for f in meta["files"]:
        name = f["filename"].replace(" ", "_")
        target = RAW / "suswood" / name
        if name.startswith("Dataset_") and "raw" not in name and not target.exists():
            target.write_bytes(get(f["content_details"]["download_url"]))


def weather():
    (RAW / "weather").mkdir(parents=True, exist_ok=True)
    if not list((RAW / "weather").glob("*.epw")):
        zipfile.ZipFile(io.BytesIO(get(EPW))).extractall(RAW / "weather")


def prices():
    import requests

    target = RAW / "prices_no3.csv"
    if target.exists():
        return
    token = os.environ.get("ENTSOE_TOKEN") or (Path.home() / ".entsoe_token").read_text().strip()
    rows = {}
    months = pd.date_range("2024-11-01", "2025-04-01", freq="MS")
    for a, b in zip(months[:-1], months[1:]):
        r = requests.get("https://web-api.tp.entsoe.eu/api", timeout=120, params={
            "securityToken": token, "documentType": "A44", "in_Domain": "10YNO-3--------J",
            "out_Domain": "10YNO-3--------J", "periodStart": a.strftime("%Y%m%d0000"),
            "periodEnd": b.strftime("%Y%m%d0000")})
        if r.status_code != 200:
            raise RuntimeError(f"ENTSO-E answered {r.status_code}")
        root = ET.fromstring(r.content)
        ns = {"n": root.tag.split("}")[0].strip("{")}
        for period in root.iterfind(".//n:Period", ns):
            start = pd.Timestamp(period.find("n:timeInterval/n:start", ns).text)
            end = pd.Timestamp(period.find("n:timeInterval/n:end", ns).text)
            step = pd.Timedelta(minutes={"PT60M": 60, "PT15M": 15}[period.find("n:resolution", ns).text])
            pts = {int(p.find("n:position", ns).text): float(p.find("n:price.amount", ns).text)
                   for p in period.findall("n:Point", ns)}
            last = None
            for i in range(int((end - start) / step)):
                last = pts.get(i + 1, last)
                rows[start + i * step] = last
    s = pd.Series(rows).sort_index().resample("1h").mean()
    s.rename("eur_mwh").rename_axis("time_utc").to_csv(target)


if __name__ == "__main__":
    measurements()
    weather()
    prices()
    print("done")
