"""BM Genel Kurulu ideal noktaları (Bailey, Strezhnev & Voeten 2017).

Erişim: ücretsiz, Harvard Dataverse. Dosya otomatik indirilir (ya da elle
data/raw/unvotes/ içine konabilir). Kapsam: 1946-2022 (oturum 1-77).

Özellikler (yönsüz; iki yön için aynı değer yazılır):
    ideal_dist  = |ideal_i - ideal_j|   (ABD öncülüğündeki liberal düzene göre tek boyut)
Oturum -> yıl dönüşümü: yıl = oturum + 1945 (1. oturum 1946).
"""
from __future__ import annotations

import re
import sys

import pandas as pd

import config
from common import (RAW, LONG_COLS, MissingData, cow_to_iso, dataverse_download, dataverse_list_files,
                    dataverse_page, directed_dyads, find_files, read_any, to_long)
from ._util import col

TABLE_EXT = r"\.(csv|tab|tsv|dta|zip)$"
SKIP = r"readme|codebook|note|doc|issue|reset|robust|descr"
CCODE = ["ccode", "cowcode", "ccode1", "cow", "statea"]
IDEAL = ["idealpointall", "idealpoint", "ideal_point_all", "ideal_point", "idealpointfp"]


def _parse(path) -> pd.DataFrame | None:
    """Dosya geçerli bir ideal nokta tablosuysa sade bir tablo döndürür, değilse None."""
    try:
        df = read_any(path)
        c = col(df, "unvotes", "ccode", CCODE)
        ip = col(df, "unvotes", "ideal", IDEAL)
    except Exception:
        return None
    s = col(df, "unvotes", "session", ["session"], required=False)
    if s is not None:
        year = pd.to_numeric(df[s], errors="coerce") + 1945
    else:
        y = col(df, "unvotes", "year", ["year"], required=False)
        if y is None:
            return None
        year = pd.to_numeric(df[y], errors="coerce")
    return pd.DataFrame({"iso": df[c].map(cow_to_iso), "year": year,
                         "ideal": pd.to_numeric(df[ip], errors="coerce")}).dropna()


def _local(folder):
    files = [f for f in find_files(folder, ["*"]) if f.is_file()
             and re.search(TABLE_EXT, f.name, re.I) and not re.search(SKIP, f.name, re.I)]
    for f in sorted(files, key=lambda p: -p.stat().st_size):
        pts = _parse(f)
        if pts is not None:
            print(f"  [unvotes] kullanılan dosya: {f.name}", file=sys.stderr)
            return pts
    return None


def _download(folder):
    listing = dataverse_list_files(config.UNVOTES_PID)
    cands = [f for f in listing if re.search(r"ideal", f["filename"], re.I)
             and re.search(TABLE_EXT, f["filename"], re.I) and not re.search(SKIP, f["filename"], re.I)]
    cands.sort(key=lambda f: -(f["size"] or 0))
    for f in cands[:4]:
        path = dataverse_download(f["id"], folder / f["filename"])
        pts = _parse(path)
        if pts is not None:
            print(f"  [unvotes] indirilen dosya: {f['filename']}", file=sys.stderr)
            return pts
    raise MissingData("Dataverse'te geçerli ideal nokta tablosu bulunamadı. Adaylar: "
                      + ", ".join(f["filename"] for f in cands[:10])
                      + f". Elle indirin: {dataverse_page(config.UNVOTES_PID)}")


def load(years, raw_dir=RAW, offline=False) -> pd.DataFrame:
    folder = raw_dir / "unvotes"
    pts = _local(folder)
    if pts is None:
        if offline:
            raise MissingData(f"BM ideal nokta tablosu yok ({folder}). "
                              f"Şuradan indirin: {dataverse_page(config.UNVOTES_PID)}")
        pts = _download(folder)

    pts = pts[pts["year"].between(min(years), max(years))]
    pts = pts.groupby(["iso", "year"], as_index=False)["ideal"].mean()
    piv = pts.pivot(index="year", columns="iso", values="ideal")
    rows = []
    for a, b in directed_dyads():
        if a in piv and b in piv:
            d = (piv[a] - piv[b]).abs().dropna()
            rows.append(pd.DataFrame({"year": d.index.astype(int), "src": a, "tgt": b,
                                      "ideal_dist": d.values}))
    if not rows:
        return pd.DataFrame(columns=LONG_COLS)
    return to_long(pd.concat(rows, ignore_index=True), ["ideal_dist"], prefix="un_")
