"""Elle doldurulan birincil kaynak tabloları (resmî raporlardan).

Bu tablolar otomatik çekilemeyen ama en güvenilir olan verileri taşır. Dosya yoksa betik
boş bir şablon oluşturur; doldurduktan sonra yeniden çalıştırın. Her satıra kaynak belgeyi yazın.

data/raw/manual/gas_imports_manual.csv
    year, supplier, importer, volume_bcm, source_doc, page
    Kaynak: EPDK "Doğal Gaz Piyasası Sektör Raporu" (yıllık), ülkelere göre ithalat tablosu.
    supplier: RUS, IRN, AZE, ... ya da LNG; o yılın toplamı için supplier = TOTAL.

data/raw/manual/tourism_arrivals_manual.csv
    year, origin, destination, arrivals, source_doc
    Kaynak: Kültür ve Turizm Bakanlığı sınır istatistikleri (yıllık).
    origin: RUS, USA, IRN, ...; o yılın toplamı için origin = TOTAL.

data/raw/manual/energy_imports_manual.csv
    year, system, item, imports_usd, source_doc, note
    Kaynak: TÜİK Dış Ticaret İstatistikleri Veri Tabanı, fasıllara göre ithalat (USD).
    system: GTS (Genel Ticaret Sistemi, 2013-) ya da OTS (Özel Ticaret Sistemi, 2000-2014).
    item: HS27 (fasıl 27, mineral yakıtlar) ya da TOTAL (aynı sistemin toplam ithalatı).
    Pay ve payda her zaman AYNI sistemden alınır. Kısmi yılları (ör. yıl içi toplam) girmeyin.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from common import RAW

TABLES = {
    "gas_imports_manual.csv": {
        "cols": ["year", "supplier", "importer", "volume_bcm", "source_doc", "page"],
        "keys": ["year", "supplier", "importer"], "value": "volume_bcm",
    },
    "tourism_arrivals_manual.csv": {
        "cols": ["year", "origin", "destination", "arrivals", "source_doc"],
        "keys": ["year", "origin", "destination"], "value": "arrivals",
    },
    "energy_imports_manual.csv": {
        "cols": ["year", "system", "item", "imports_usd", "source_doc"],
        "keys": ["year", "system", "item"], "value": "imports_usd",
        "code": r"^(GTS|OTS|HS27|TOTAL)$",
    },
}
CODE = re.compile(r"^([A-Z]{3}|TOTAL|LNG)$")


def load(name: str, years, raw_dir=RAW) -> tuple[pd.DataFrame, list[str]]:
    """(tablo, uyarılar). Dosya yoksa şablon yazar ve boş tablo döndürür."""
    spec = TABLES[name]
    path = Path(raw_dir) / "manual" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=spec["cols"]).to_csv(path, index=False)
        return pd.DataFrame(columns=spec["cols"]), [f"{name}: şablon oluşturuldu ({path}); doldurulmayı bekliyor"]

    df = pd.read_csv(path, dtype=str).fillna("")
    warns = []
    missing = [c for c in spec["cols"] if c not in df.columns]
    if missing:
        return pd.DataFrame(columns=spec["cols"]), [f"{name}: eksik sütunlar {missing}; tablo kullanılmadı"]
    df = df[spec["cols"]]
    df = df[df[spec["keys"][0]].str.strip() != ""]
    if df.empty:
        return df, [f"{name}: henüz satır yok"]

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df[spec["value"]] = pd.to_numeric(df[spec["value"]].str.replace(",", "."), errors="coerce")
    code = re.compile(spec.get("code", CODE.pattern))
    for k in spec["keys"][1:]:
        df[k] = df[k].str.strip().str.upper()
    bad = df["year"].isna() | df[spec["value"]].isna() | (df[spec["value"]] < 0)
    for k in spec["keys"][1:]:
        bad |= ~df[k].str.match(code)
    if bad.any():
        warns.append(f"{name}: {int(bad.sum())} geçersiz satır atlandı (yıl, kod ya da değer hatalı)")
    no_src = df["source_doc"].str.strip() == ""
    if no_src.any():
        warns.append(f"{name}: {int(no_src.sum())} satırda kaynak belge yazılmamış")
    df = df[~bad]
    dup = df.duplicated(spec["keys"], keep=False)
    if dup.any():
        warns.append(f"{name}: {int(dup.sum())} yinelenen anahtar satırı; ilki kullanıldı")
        df = df.drop_duplicates(spec["keys"])
    df["year"] = df["year"].astype(int)
    df = df[df["year"].between(min(years), max(years))]
    return df.reset_index(drop=True), warns
