"""Ortak yardımcılar: ülke kodları, dosya okuma, Dataverse indirme, uzun format."""
from __future__ import annotations

import io
import unicodedata
import zipfile
from itertools import permutations
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Uzun formatın sütunları: her satır = (yıl, kaynak ülke, hedef ülke, özellik, değer)
LONG_COLS = ["year", "src", "tgt", "feature", "value"]

# Dörtlü: ISO3 -> COW kodu, BM M49 kodu (Comtrade), olası isim yazımları
COUNTRIES: dict[str, dict] = {
    "USA": {"cow": 2, "m49": 842,
            "names": ["united states", "united states of america", "usa", "us", "u.s."]},
    "RUS": {"cow": 365, "m49": 643,
            "names": ["russia", "russian federation", "soviet union", "ussr"]},
    "IRN": {"cow": 630, "m49": 364,
            "names": ["iran", "iran, islamic republic of", "islamic republic of iran",
                      "iran (islamic republic of)", "iran, islamic rep."]},
    "TUR": {"cow": 640, "m49": 792,
            "names": ["turkey", "turkiye", "tuerkiye", "republic of turkiye"]},
}


class MissingData(Exception):
    """Ham veri bulunamadığında atılır; mesaj, kullanıcının ne yapması gerektiğini söyler."""


# ---------------------------------------------------------------- ülke eşlemeleri
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.lower().replace("_", " ").split())


_COW = {v["cow"]: k for k, v in COUNTRIES.items()}
_M49 = {v["m49"]: k for k, v in COUNTRIES.items()}
_NAMES = {_norm(n): k for k, v in COUNTRIES.items() for n in v["names"]}
_NAMES.update({k.lower(): k for k in COUNTRIES})


def cow_to_iso(x) -> str | None:
    try:
        return _COW.get(int(x))
    except (TypeError, ValueError):
        return None


def m49_to_iso(x) -> str | None:
    try:
        return _M49.get(int(x))
    except (TypeError, ValueError):
        return None


def name_to_iso(x) -> str | None:
    """ISO3 kodu ya da ülke adı alır; dörtlüden biri değilse None döner."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    return _NAMES.get(_norm(x))


def directed_dyads() -> list[tuple[str, str]]:
    return list(permutations(COUNTRIES, 2))  # 12 yönlü ikili


# ---------------------------------------------------------------- sütun ve dosya bulma
def find_column(df: pd.DataFrame, candidates: Sequence[str], required: bool = True,
                what: str = "") -> str | None:
    """Aday isimlerden ilk eşleşen sütunu döndürür (büyük/küçük harf ve boşluk duyarsız)."""
    lookup = {_norm(c): c for c in df.columns}
    for cand in candidates:
        if _norm(cand) in lookup:
            return lookup[_norm(cand)]
    if required:
        raise KeyError(
            f"{what or 'Gerekli'} sütun bulunamadı. Adaylar: {list(candidates)}. "
            f"Dosyadaki sütunlar: {list(df.columns)[:40]}. "
            "config.py içindeki COLUMN_OVERRIDES ile elle eşleyebilirsiniz."
        )
    return None


def find_files(folder: Path, patterns: Iterable[str]) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    out: list[Path] = []
    for p in patterns:
        out.extend(sorted(folder.glob(p)))
    return list(dict.fromkeys(out))  # sırayı koruyarak tekrarları at


def read_any(path: Path, **kw) -> pd.DataFrame:
    """csv / tsv / tab / txt / dta / xlsx / zip (içindeki ilk tablo) okur."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".zip":
        with zipfile.ZipFile(path) as z:
            inner = [n for n in z.namelist()
                     if n.lower().endswith((".csv", ".tsv", ".tab", ".txt", ".dta", ".xlsx"))]
            if not inner:
                raise MissingData(f"{path.name} içinde okunabilir tablo yok.")
            frames = []
            for name in inner:
                data = io.BytesIO(z.read(name))
                frames.append(_read_buffer(data, Path(name).suffix.lower(), **kw))
            return pd.concat(frames, ignore_index=True)
    with open(path, "rb") as fh:
        return _read_buffer(io.BytesIO(fh.read()), suf, **kw)


def _read_buffer(buf: io.BytesIO, suf: str, **kw) -> pd.DataFrame:
    if suf == ".dta":
        return pd.read_stata(buf, **kw)
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(buf, **kw)
    sep = "\t" if suf in (".tsv", ".tab", ".txt") else ","
    return pd.read_csv(buf, sep=sep, low_memory=False, **kw)


# ---------------------------------------------------------------- Harvard Dataverse
DATAVERSE = "https://dataverse.harvard.edu"


def dataverse_page(persistent_id: str) -> str:
    return f"{DATAVERSE}/dataset.xhtml?persistentId={persistent_id}"


def _dv_headers() -> dict:
    """Açık bir kimlik; varsa ücretsiz Dataverse API anahtarı (ortam değişkeni DATAVERSE_API_TOKEN)."""
    import os

    h = {"User-Agent": "dyad-vector-research/0.1 (academic; python-requests)"}
    token = os.environ.get("DATAVERSE_API_TOKEN")
    if token:
        h["X-Dataverse-key"] = token
    return h


def dataverse_list_files(persistent_id: str) -> list[dict]:
    """Bir Dataverse veri setinin dosya listesini döndürür: [{id, filename, size}].
    Erişim reddedilirse MissingData atar ve elle indirme talimatı verir."""
    import requests

    r = requests.get(f"{DATAVERSE}/api/datasets/:persistentId/",
                     params={"persistentId": persistent_id}, headers=_dv_headers(), timeout=60)
    if r.status_code in (401, 403, 429):
        raise MissingData(
            f"Harvard Dataverse API isteği reddetti (HTTP {r.status_code}). Çözümler: "
            f"(1) dataverse.harvard.edu'da ücretsiz hesap açıp API anahtarını DATAVERSE_API_TOKEN "
            f"ortam değişkenine koyun, ya da (2) dosyayı tarayıcıdan indirin: {dataverse_page(persistent_id)}"
        )
    r.raise_for_status()
    files = r.json()["data"]["latestVersion"]["files"]
    return [{"id": f["dataFile"]["id"],
             "filename": f["dataFile"].get("originalFileName") or f["dataFile"]["filename"],
             "size": f["dataFile"].get("filesize")} for f in files]


def dataverse_download(file_id: int, dest: Path) -> Path:
    """Dosyayı özgün biçimiyle indirir; zaten varsa yeniden indirmez."""
    import requests

    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(f"{DATAVERSE}/api/access/datafile/{file_id}", params={"format": "original"},
                      headers=_dv_headers(), stream=True, timeout=600) as r:
        if r.status_code in (401, 403, 429):
            raise MissingData(f"Dataverse dosya indirmeyi reddetti (HTTP {r.status_code}); "
                              f"dosyayı tarayıcıdan indirip {dest.parent} içine koyun.")
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    return dest


# ---------------------------------------------------------------- uzun format
def to_long(df: pd.DataFrame, feature_cols: Sequence[str], prefix: str = "") -> pd.DataFrame:
    """year, src, tgt + özellik sütunlarından uzun format üretir."""
    if df.empty:
        return pd.DataFrame(columns=LONG_COLS)
    out = df.melt(id_vars=["year", "src", "tgt"], value_vars=list(feature_cols),
                  var_name="feature", value_name="value")
    out["feature"] = prefix + out["feature"].astype(str)
    out["year"] = out["year"].astype(int)
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out[LONG_COLS]


def keep_quad(df: pd.DataFrame, years: Sequence[int]) -> pd.DataFrame:
    """Sadece dörtlü içindeki, farklı ülkeli ve istenen yıllardaki satırları tutar."""
    m = df["src"].notna() & df["tgt"].notna() & (df["src"] != df["tgt"])
    m &= df["year"].between(min(years), max(years))
    return df.loc[m].copy()
