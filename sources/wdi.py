"""Dünya Bankası WDI: dörtlü için ülke-yıl göstergeleri.

Erişim: ücretsiz, anahtar gerektirmez (api.worldbank.org/v2).
Ham yanıtlar data/raw/wdi/<gösterge>_<başlangıç>_<bitiş>.json olarak saklanır.
config.MODEL_CACHE_DAYS günden yeni önbellek varsa internete çıkılmaz (--refresh ile zorlanır).
--offline: yalnızca önbellek; istenen aralık yoksa o göstergenin en yeni önbelleği kullanılır.
Gösterge listesi: config.WDI_INDICATORS. Askeri harcama serilerinin kaynağı SIPRI'dir.

Çıktı (ülke-yıl, uzun): year, iso3, indicator, value
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import config
from common import COUNTRIES, RAW, MissingData
from ._http import Fetcher, SourceDown, fresh, newest

API = "https://api.worldbank.org/v2/country/{countries}/indicator/{indicator}"
COLS = ["year", "iso3", "indicator", "value"]


def _cache_path(raw_dir: Path, indicator: str, years) -> Path:
    return Path(raw_dir) / "wdi" / f"{indicator}_{min(years)}_{max(years)}.json"


def _parse(js: list, indicator: str) -> pd.DataFrame:
    rows = []
    for d in js[1] or []:
        year, value = str(d.get("date", "")), d.get("value")
        iso = d.get("countryiso3code") or (d.get("country") or {}).get("id")
        if value is None or not year.isdigit() or iso not in COUNTRIES:
            continue
        rows.append({"year": int(year), "iso3": iso, "indicator": indicator, "value": float(value)})
    return pd.DataFrame(rows, columns=COLS)


def load(years, raw_dir=RAW, offline=False, refresh=False) -> tuple[pd.DataFrame, list[str]]:
    """(ülke-yıl tablosu, notlar) döndürür. Hiç veri yoksa MissingData atar."""
    fetch = Fetcher("wdi", max_seconds=120, read_timeout=60)
    max_age = getattr(config, "MODEL_CACHE_DAYS", 30)
    inds = list(config.WDI_INDICATORS)
    parts, notes, down = [], [], False
    for n, ind in enumerate(inds, 1):
        path = _cache_path(raw_dir, ind, years)
        js = None
        if fresh(path, max_age) and not refresh:
            js = json.loads(path.read_text())
        elif not offline and not down:
            try:
                js = fetch.get_json(API.format(countries=";".join(COUNTRIES), indicator=ind),
                                    params={"format": "json", "date": f"{min(years)}:{max(years)}",
                                            "per_page": 20000},
                                    tag=f"{n}/{len(inds)} {ind}")
                if not isinstance(js, list) or len(js) < 2 or js[1] is None:
                    msg = js[0].get("message") if isinstance(js, list) and js and isinstance(js[0], dict) else js
                    notes.append(f"{ind}: WDI veri döndürmedi ({msg})")
                    js = None
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(js))
            except SourceDown as exc:
                down = True
                notes.append(str(exc))
            except Exception as exc:
                notes.append(f"{ind}: API başarısız ({exc.__class__.__name__}: {exc})")
        if js is None:   # ağ yok ya da başarısız: bu gösterge için en yeni önbellek
            old = newest(Path(raw_dir, "wdi").glob(f"{ind}_*.json"))
            if old is not None:
                js = json.loads(old.read_text())
                notes.append(f"{ind}: eski önbellek kullanıldı ({old.name})")
            else:
                notes.append(f"{ind}: veri yok")
                continue
        parts.append(_parse(js, ind))
    if not parts:
        raise MissingData("WDI verisi alınamadı ve önbellek yok. İnternet bağlantısını kontrol edin "
                          f"ya da {Path(raw_dir) / 'wdi'} klasörünü doldurun.")
    out = pd.concat(parts, ignore_index=True)
    out = out[out["year"].between(min(years), max(years))]
    return out.sort_values(COLS[:3]).reset_index(drop=True), notes
