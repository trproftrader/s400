"""Doğal gaz akışları: UN Comtrade, HS 271121 (boru hattı gazı) ve 271111 (LNG).

Erişim: ücretsiz. COMTRADE_KEY ortam değişkeni varsa anahtarlı API, yoksa önizleme API'si.
Ham yanıtlar data/raw/gas/_comtrade_gas_raw_<başlangıç>_<bitiş>.csv olarak saklanır.
config.MODEL_CACHE_DAYS günden yeni önbellek varsa internete çıkılmaz (--refresh ile zorlanır).
--offline: yalnızca önbellek; istenen aralık yoksa en yeni önbellek kullanılır.

İki beyan birlikte çekilir:
  importer_reported : Türkiye'nin (ithalatçı) Rusya/İran/dünyadan ithalat beyanı
  exporter_reported : Rusya ve İran'ın (ihracatçı) Türkiye'ye ihracat beyanı (ayna kontrolü)

Çıktı: year, supplier, importer, hs, basis, value_usd, net_kg, status
  status = observed | suspect (config.GAS_SUSPECT'te listelenen bilinen artefaktlar)
Not: Rusya 2022'den, İran ise çoğu yılda beyan yayımlamıyor; exporter_reported bu yıllarda boş kalır.
Güvenilir hacim (milyar m³) için EPDK raporlarından doldurulan elle tablo önceliklidir
(sources/manual_tables.py, gas_imports_manual.csv).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd

import config
from common import COUNTRIES, RAW, MissingData, m49_to_iso
from ._http import Fetcher, SourceDown, fresh, newest

PREVIEW = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
KEYED = "https://comtradeapi.un.org/data/v1/get/C/A/HS"
COLS = ["year", "supplier", "importer", "hs", "basis", "value_usd", "net_kg", "status"]
TUR, RUS, IRN = (str(COUNTRIES[k]["m49"]) for k in ("TUR", "RUS", "IRN"))


def _requests(years):
    """(raporlayan, akış, ortaklar) üçlüleri."""
    return [(TUR, "M", f"{RUS},{IRN},0"),    # Türkiye'nin ithalatı: Rusya, İran, dünya
            (RUS, "X", TUR),                  # Rusya'nın Türkiye'ye ihracatı
            (IRN, "X", TUR)]                  # İran'ın Türkiye'ye ihracatı


def _fetch(years) -> pd.DataFrame:
    key = os.environ.get("COMTRADE_KEY", "").strip()
    url, headers = (KEYED, {"Ocp-Apim-Subscription-Key": key}) if key else (PREVIEW, {})
    fetch = Fetcher("comtrade_gas", max_seconds=120, read_timeout=60)
    fetch.log("COMTRADE_KEY bulundu; anahtarlı API kullanılıyor" if key else
              "COMTRADE_KEY yok; sınırlı önizleme API'si kullanılıyor (yavaş olabilir)")
    yrs = list(range(min(years), max(years) + 1))
    jobs = [(rep, flow, partners, yrs[i:i + 12])          # API tek istekte en çok 12 dönem kabul eder
            for rep, flow, partners in _requests(years) for i in range(0, len(yrs), 12)]
    rows = []
    for n, (reporter, flow, partners, chunk) in enumerate(jobs, 1):
        js = fetch.get_json(url, headers=headers,
                            params={"reporterCode": reporter, "partnerCode": partners, "flowCode": flow,
                                    "period": ",".join(map(str, chunk)),
                                    "cmdCode": ",".join(config.GAS_HS_CODES)},
                            tag=f"{n}/{len(jobs)} raporlayan {reporter} {flow} {chunk[0]}-{chunk[-1]}")
        rows.extend((js or {}).get("data", []) or [])
        time.sleep(1.0)
    if not rows:
        raise MissingData("Comtrade gaz sorgusu boş döndü.")
    return pd.DataFrame(rows)


def _tidy(raw: pd.DataFrame) -> pd.DataFrame:
    for c, total in (("motCode", 0), ("customsCode", "C00"), ("partner2Code", 0)):
        if c in raw.columns:   # yalnızca toplam satırlar
            raw = raw[raw[c].isna() | (raw[c].astype(str) == str(total))]
    rep = raw["reporterCode"].map(m49_to_iso)
    par = raw["partnerCode"].map(lambda x: "WLD" if str(x) == "0" else m49_to_iso(x))
    is_imp = raw["flowCode"].astype(str) == "M"
    out = pd.DataFrame({
        "year": pd.to_numeric(raw["period"], errors="coerce"),
        "supplier": par.where(is_imp, rep),
        "importer": rep.where(is_imp, par),
        "hs": raw["cmdCode"].astype(str),
        "basis": is_imp.map({True: "importer_reported", False: "exporter_reported"}),
        "value_usd": pd.to_numeric(raw.get("primaryValue"), errors="coerce"),
        "net_kg": pd.to_numeric(raw.get("netWgt"), errors="coerce"),
    }).dropna(subset=["year", "supplier", "importer"])
    out["year"] = out["year"].astype(int)
    out = out.groupby(["year", "supplier", "importer", "hs", "basis"], as_index=False)[
        ["value_usd", "net_kg"]].sum(min_count=1)
    out["status"] = "observed"
    for sup, imp, y0 in config.GAS_SUSPECT:
        m = (out["supplier"] == sup) & (out["importer"] == imp) & (out["year"] >= y0)
        out.loc[m, "status"] = "suspect"
    return out[COLS].sort_values(COLS[:5]).reset_index(drop=True)


def load(years, raw_dir=RAW, offline=False, refresh=False) -> pd.DataFrame:
    folder = Path(raw_dir) / "gas"
    cache = folder / f"_comtrade_gas_raw_{min(years)}_{max(years)}.csv"
    max_age = getattr(config, "MODEL_CACHE_DAYS", 30)
    raw = None
    if fresh(cache, max_age) and not refresh:
        raw = pd.read_csv(cache)
    elif not offline:
        try:
            raw = _fetch(years)
            cache.parent.mkdir(parents=True, exist_ok=True)
            raw.to_csv(cache, index=False)
        except (SourceDown, MissingData, Exception) as exc:
            Fetcher("comtrade_gas").log(f"API başarısız ({exc.__class__.__name__}: {exc}); önbellek deneniyor")
    if raw is None:
        old = newest(folder.glob("_comtrade_gas_raw*.csv"))
        if old is None:
            raise MissingData(f"Comtrade gaz verisi yok ({folder}). İnternet bağlantısıyla yeniden çalıştırın; "
                              "ücretsiz COMTRADE_KEY daha hızlı ve güvenilirdir.")
        raw = pd.read_csv(old)
    out = _tidy(raw)
    return out[out["year"].between(min(years), max(years))]
