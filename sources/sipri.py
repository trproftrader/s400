"""SIPRI silah transferleri (TIV: trend gösterge değeri, milyon).

Erişim: ücretsiz, armstransfers.sipri.org web aracından CSV dışa aktarımı.
SIPRI'nin kullanım koşullarına uyun ve kaynak gösterin.

data/raw/sipri/ içine konabilecek dosya türleri (biçim otomatik tanınır):
  1) Tedarikçi tablosu: "Recipient" sütunu + yıllar. Tedarikçi ülke dosya adında olmalı
     (örnek: sipri_USA.csv, sipri_Russia.csv, sipri_Turkiye.csv, sipri_Iran.csv).
     SIPRI bu tablolarda tedarikçiyi açıklama satırlarına her zaman yazmıyor.
  2) Toplam ithalat tablosu: "Recipient" sütunu + yıllar, tedarikçi yok (bütün tedarikçiler).
     Adında ülke geçmeyen alıcı tablosu otomatik olarak toplam ithalat kabul edilir.
     Silah bağımlılığı payının paydası olarak kullanılır.
  3) Düzenli: supplier, recipient, year, tiv   ya da   Supplier, Recipient, yıllar...

Özellikler (yönlü, src = tedarikçi, tgt = alıcı):
    tiv           A'dan B'ye teslim edilen silahların TIV değeri
    import_share  B'nin o yılki toplam silah ithalatında A'nın payı (toplam tablosu varsa)
Not: SIPRI 1992 öncesi için 'Soviet Union' kullanır; bu, RUS'a eşlenir.
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import COUNTRIES, RAW, LONG_COLS, MissingData, _norm, find_files, keep_quad, to_long
from ._util import col, to_iso_series


def _num(s: pd.Series) -> pd.Series:
    """'0 ' gibi boşluklu ya da '6.6%' gibi değerleri temizleyip sayıya çevirir."""
    return pd.to_numeric(s.astype(str).str.strip().str.rstrip("%"), errors="coerce")


def _year_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if re.fullmatch(r"\s*(19|20)\d{2}\s*", str(c))]


def _country_in(text: str) -> str | None:
    """Metinde geçen ilk dörtlü ülkesinin ISO3 kodu (en erken geçen isim kazanır)."""
    t = " " + _norm(text) + " "
    best = None
    for iso, info in COUNTRIES.items():
        for name in [*info["names"], iso.lower()]:
            if len(name.replace(".", "")) <= 2:   # "us" gibi kısa adlar İngilizce metinde yanıltır
                continue
            m = re.search(r"(?<![a-z])" + re.escape(_norm(name)) + r"(?![a-z])", t)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), iso)
    return best[1] if best else None


def _read_sipri(path) -> tuple[pd.DataFrame, str]:
    """SIPRI dışa aktarımları başta açıklama satırları içerir; başlık satırını kendimiz buluruz."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        grid = pd.read_excel(path, header=None)
        lines = [",".join("" if pd.isna(v) else str(v) for v in row) for row in grid.values]
        sep = ","
    else:
        lines = path.read_bytes().decode("utf-8-sig", errors="replace").splitlines()
        sep = max([",", ";", "\t"], key="\n".join(lines[:60]).count)

    def score(line: str) -> int:
        n_years = len(re.findall(r"(?<!\d)(19[5-9]\d|20[0-4]\d)(?!\d)", line))
        has_label = bool(re.search(r"supplier|recipient|seller|buyer|exporter|importer", line, re.I))
        return line.count(sep) + 5 * min(n_years, 20) + 50 * has_label

    start = max(range(min(60, len(lines))), key=lambda i: score(lines[i]))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), sep=sep, on_bad_lines="skip",
                     low_memory=False, dtype=str)
    return df, "\n".join(lines[:start])


def _wide_to_long(df, id_col, value_name):
    yc = _year_cols(df)
    if not yc:
        raise KeyError("SIPRI dosyasında yıl sütunları yok.")
    long = df.melt(id_vars=[id_col], value_vars=yc, var_name="year", value_name=value_name)
    long["year"] = pd.to_numeric(long["year"].astype(str).str.strip(), errors="coerce")
    long[value_name] = _num(long[value_name])
    return long


def _parse_file(path):
    """('dyad', df[src,tgt,year,tiv]) ya da ('totals', df[tgt,year,total]) döndürür."""
    df, preamble = _read_sipri(path)
    s = col(df, "sipri", "src", ["supplier", "seller", "exporter"], required=False)
    r = col(df, "sipri", "tgt", ["recipient", "buyer", "importer"], required=False)
    if s is None and r is None:
        raise KeyError(f"{path.name}: tedarikçi/alıcı sütunu yok. Sütunlar: {list(df.columns)[:8]}")

    if s is not None and r is not None:                      # iki taraf da sütunda
        y = col(df, "sipri", "year", ["year", "year of delivery"], required=False)
        if y is not None:
            v = col(df, "sipri", "tiv", ["tiv", "sipri tiv", "tiv delivered", "value"])
            out = pd.DataFrame({"src": df[s], "tgt": df[r], "year": _num(df[y]), "tiv": _num(df[v])})
        else:
            yc = _year_cols(df)
            long = df.melt(id_vars=[s, r], value_vars=yc, var_name="year", value_name="tiv")
            out = pd.DataFrame({"src": long[s], "tgt": long[r],
                                "year": _num(long["year"]), "tiv": _num(long["tiv"])})
        return "dyad", out

    fixed = _country_in(path.stem.replace("_", " ").replace("-", " ")) or _country_in(preamble)
    if r is not None:                                        # yalnız alıcı sütunu
        long = _wide_to_long(df, r, "v").rename(columns={r: "tgt"})
        if fixed is None:
            print(f"  [sipri] {path.name}: tedarikçi yok -> toplam ithalat tablosu olarak kullanılıyor.",
                  file=sys.stderr)
            return "totals", long.rename(columns={"v": "total"})
        return "dyad", long.rename(columns={"v": "tiv"}).assign(src=fixed)
    long = _wide_to_long(df, s, "v").rename(columns={s: "src"})  # yalnız tedarikçi sütunu
    if fixed is None:
        raise KeyError(f"{path.name}: alıcı ülke bulunamadı. Dosya adına alıcıyı ekleyin "
                       f"(örnek: sipri_imports_Turkiye.csv).")
    return "dyad", long.rename(columns={"v": "tiv"}).assign(tgt=fixed)


def load(years, raw_dir=RAW, offline=False) -> pd.DataFrame:
    folder = raw_dir / "sipri"
    files = find_files(folder, ["*.csv", "*.xlsx"])
    if not files:
        raise MissingData(
            f"SIPRI dosyası yok. armstransfers.sipri.org'dan her tedarikçi için TIV tablosunu "
            f"dışa aktarıp {folder} içine koyun (dosya adında tedarikçi ülke olsun)."
        )
    dyads, totals = [], []
    for f in files:
        try:
            kind, part = _parse_file(f)
        except Exception as exc:  # şirket gelirleri gibi ilgisiz SIPRI dosyalarını atla
            print(f"  [sipri] {f.name} atlandı: {exc}", file=sys.stderr)
            continue
        (dyads if kind == "dyad" else totals).append(part)
    if not dyads:
        raise MissingData(
            "SIPRI klasöründe yalnızca toplam ithalat tablosu var; ikili veri yok. Her tedarikçi "
            "(ABD, Rusya, Türkiye, İran) için ayrı TIV tablosu indirip adını sipri_<Ülke>.csv yapın."
        )

    df = pd.concat(dyads, ignore_index=True)
    df["src"] = to_iso_series(df["src"])
    df["tgt"] = to_iso_series(df["tgt"])
    covered = set(df["src"].dropna())   # tablosu elimizde olan tedarikçiler
    df = keep_quad(df.dropna(subset=["year"]), years)
    df["tiv"] = df["tiv"].fillna(0)   # SIPRI'de boş hücre = teslimat tespit edilmedi
    df = df.groupby(["year", "src", "tgt"])["tiv"].sum()
    # Tedarikçinin tablosunda görünmeyen alıcı = o yıl transfer yok (0), eksik veri değil
    grid = pd.MultiIndex.from_tuples(
        [(y, a, b) for y in years for a in sorted(covered) for b in COUNTRIES if a != b],
        names=["year", "src", "tgt"])
    if len(grid) == 0:
        return pd.DataFrame(columns=LONG_COLS)
    df = df.reindex(grid, fill_value=0).reset_index()
    missing = sorted(set(COUNTRIES) - covered)
    if missing:
        print(f"  [sipri] tedarikçi tablosu eksik: {missing} (bu ülkelerin ihracatı boş kalacak)",
              file=sys.stderr)
    feats = ["tiv"]

    if totals:
        tot = pd.concat(totals, ignore_index=True)
        tot["tgt"] = to_iso_series(tot["tgt"])
        tot = tot.dropna(subset=["tgt", "year"]).groupby(["tgt", "year"], as_index=False)["total"].sum()
        df = df.merge(tot, on=["tgt", "year"], how="left")
        df["import_share"] = np.where(df["total"] > 0, df["tiv"] / df["total"], np.nan)
        feats.append("import_share")
    return to_long(df, feats, prefix="sipri_")
