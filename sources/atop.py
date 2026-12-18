"""ATOP 5.1 ittifak yükümlülükleri (yönlü ikili-yıl dosyası).

Erişim: ücretsiz. atopdata.org adresinden ATOP 5.1 indirilir; içindeki
dyad-year dosyası (adı genellikle 'atop5_1ddyr' ile başlar) data/raw/atop/ klasörüne konur.
Kapsam: 1815-2018.
"""
from __future__ import annotations

import pandas as pd

from common import RAW, LONG_COLS, MissingData, cow_to_iso, find_files, keep_quad, read_any, to_long
from ._util import col

OBLIGATIONS = {
    "defense": ["defense", "atop_defense"],
    "offense": ["offense", "atop_offense"],
    "neutral": ["neutral", "atop_neutral"],
    "nonagg": ["nonagg", "atop_nonagg"],
    "consul": ["consul", "atop_consul"],
}


def load(years, raw_dir=RAW, offline=False) -> pd.DataFrame:
    folder = raw_dir / "atop"
    files = find_files(folder, ["*ddyr*.csv", "*ddyr*.dta", "*ddyr*.zip", "*.csv"])
    if not files:
        raise MissingData(
            f"ATOP dosyası yok. atopdata.org'dan ATOP 5.1'i indirip dyad-year dosyasını "
            f"{folder} içine koyun."
        )
    df = read_any(files[0])
    a = col(df, "atop", "src", ["statea", "ccode1", "state_a"])
    b = col(df, "atop", "tgt", ["stateb", "ccode2", "state_b"])
    y = col(df, "atop", "year", ["year"])
    out = pd.DataFrame({"year": pd.to_numeric(df[y], errors="coerce"),
                        "src": df[a].map(cow_to_iso), "tgt": df[b].map(cow_to_iso)})
    feats = []
    for name, cands in OBLIGATIONS.items():
        c = col(df, "atop", name, cands, required=False)
        if c is not None:
            out[name] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(0, 1)
            feats.append(name)
    out = keep_quad(out.dropna(subset=["year"]), years)
    if out.empty:
        return pd.DataFrame(columns=LONG_COLS)
    out = out.groupby(["year", "src", "tgt"], as_index=False)[feats].max()
    return to_long(out, feats, prefix="atop_")
