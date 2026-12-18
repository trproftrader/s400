"""Enerji bağımlılığı: UN Comtrade, HS 27 (mineral yakıtlar) ithalatı.

Erişim: ücretsiz. Anahtar yoksa sınırlı 'public preview' uç noktası denenir.
Daha güvenilir kullanım için comtradeplus.un.org'dan ücretsiz anahtar alıp
COMTRADE_KEY ortam değişkenine koyun.

API çalışmazsa elle yedek: data/raw/energy/energy_manual.csv
    reporter, partner, year, energy_imports_usd, total_energy_imports_usd

Özellikler (yönlü, src = ithalatçı, tgt = tedarikçi):
    energy_imports_usd, energy_import_share  (src'nin HS27 ithalatında tgt'nin payı)
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

import config
from common import COUNTRIES, RAW, LONG_COLS, MissingData, find_files, keep_quad, m49_to_iso, read_any, to_long
from ._util import col, to_iso_series

PREVIEW = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
KEYED = "https://comtradeapi.un.org/data/v1/get/C/A/HS"


def _fetch_api(years) -> pd.DataFrame:
    import requests

    key = os.environ.get("COMTRADE_KEY", "").strip()
    if key:
        url, headers = KEYED, {"Ocp-Apim-Subscription-Key": key}
        print("  [comtrade_energy] COMTRADE_KEY bulundu; anahtarlı API kullanılıyor.", file=sys.stderr)
    else:
        url, headers = PREVIEW, {}
        print("  [comtrade_energy] COMTRADE_KEY tanımlı değil; sınırlı önizleme API'si deneniyor.",
              file=sys.stderr)
    m49 = [str(v["m49"]) for v in COUNTRIES.values()]
    yrs = list(range(min(years), max(years) + 1))
    rows = []
    # Her raporlayan için ayrı istek (çoklu raporlayan + çoklu yıl önizlemede 400 döndürüyor)
    for rep in m49:
        partners = ",".join([p for p in m49 if p != rep] + ["0"])
        for i in range(0, len(yrs), 12):  # API tek istekte en çok 12 dönem kabul eder
            params = {"reporterCode": rep, "partnerCode": partners,
                      "period": ",".join(map(str, yrs[i:i + 12])),
                      "cmdCode": config.COMTRADE_HS, "flowCode": "M"}
            r = requests.get(url, params=params, headers=headers, timeout=120)
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code} (raporlayan {rep}): {r.text[:300]}")
            got = r.json().get("data", []) or []
            print(f"  [comtrade_energy] raporlayan {rep}: {len(got)} kayıt", file=sys.stderr)
            rows.extend(got)
            time.sleep(1.2)
    if not rows:
        raise MissingData("Comtrade boş yanıt döndürdü.")
    raw = pd.DataFrame(rows)
    # Alt kırılımları (taşıma şekli, gümrük rejimi, ikinci ortak) at; yalnızca toplam satırlar kalsın
    for c, total in (("motCode", 0), ("customsCode", "C00"), ("partner2Code", 0)):
        if c in raw.columns:
            raw = raw[raw[c].isna() | (raw[c].astype(str) == str(total))]
    raw["value"] = pd.to_numeric(raw["primaryValue"], errors="coerce")
    raw["year"] = pd.to_numeric(raw["period"], errors="coerce")
    tot = raw[raw["partnerCode"] == 0].groupby(["reporterCode", "year"])["value"].sum()
    bil = raw[raw["partnerCode"] != 0].groupby(["reporterCode", "partnerCode", "year"])["value"].sum()
    df = bil.reset_index().merge(tot.rename("total").reset_index(), on=["reporterCode", "year"], how="left")
    return pd.DataFrame({"reporter": df["reporterCode"].map(m49_to_iso),
                         "partner": df["partnerCode"].map(m49_to_iso),
                         "year": df["year"],
                         "energy_imports_usd": df["value"],
                         "total_energy_imports_usd": df["total"]})


def _zero_fill_reliable(out: pd.DataFrame) -> pd.DataFrame:
    """Comtrade sıfır akışları yazmaz. Güvenilir bir raporlayıcı o yıl dünya toplamını beyan
    etmişse ve bir ortak tabloda yoksa, o ortaktan ithalat 0 kabul edilir (ör. ABD'nin İran'dan)."""
    rows = []
    for (y, a), g in out.groupby(["year", "src"]):
        until = config.TRADE_RELIABLE_UNTIL.get(a)
        if until is None or y > until or g["total"].isna().all():
            continue
        total = g["total"].dropna().iloc[0]
        for b in COUNTRIES:
            if b != a and b not in set(g["tgt"]):
                rows.append({"year": y, "src": a, "tgt": b, "energy_imports_usd": 0.0, "total": total})
    if rows:
        out = pd.concat([out, pd.DataFrame(rows)], ignore_index=True)
    return out


def load(years, raw_dir=RAW, offline=False) -> pd.DataFrame:
    df = None
    if not offline:
        try:
            df = _fetch_api(years)
        except Exception as exc:
            print(f"  [comtrade_energy] API başarısız ({exc.__class__.__name__}: {exc}); elle yedeğe geçiliyor.",
                  file=sys.stderr)
    if df is None:
        files = find_files(raw_dir / "energy", ["energy_manual*.csv", "*.csv"])
        if not files:
            raise MissingData(f"Comtrade'e ulaşılamadı; {raw_dir / 'energy'} içine energy_manual.csv koyun.")
        df = read_any(files[0])

    r = col(df, "comtrade_energy", "src", ["reporter"])
    p = col(df, "comtrade_energy", "tgt", ["partner"])
    y = col(df, "comtrade_energy", "year", ["year"])
    v = col(df, "comtrade_energy", "value", ["energy_imports_usd"])
    t = col(df, "comtrade_energy", "total", ["total_energy_imports_usd"], required=False)
    out = pd.DataFrame({"year": pd.to_numeric(df[y], errors="coerce"),
                        "src": to_iso_series(df[r]), "tgt": to_iso_series(df[p]),
                        "energy_imports_usd": pd.to_numeric(df[v], errors="coerce"),
                        "total": pd.to_numeric(df[t], errors="coerce") if t else np.nan})
    out = keep_quad(out.dropna(subset=["year"]), years)
    if out.empty:
        return pd.DataFrame(columns=LONG_COLS)
    out = _zero_fill_reliable(out)
    out["energy_import_share"] = out["energy_imports_usd"] / out["total"]
    return to_long(out, ["energy_imports_usd", "energy_import_share"]).dropna(subset=["value"])
