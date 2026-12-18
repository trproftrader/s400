"""Kilit kararlar kronolojisi (data/raw/chronology/key_events.csv) -> yıllık değişkenler.

İki çıktı üretir:
  1. events_dyad_year : her yönlü ikili-yıl için hamle türü sayıları (ör. U_LEGISLATE = 2)
  2. regimes          : config.MODEL_REGIMES'teki her rejimin o yıl yürürlükte olduğu süre oranı (0-1)
     Örnek: CAATSA 14 Aralık 2020'de başladı -> 2020 için ~0.05, 2021 için 1.0

Tarih hassasiyeti 'ay' olan olaylar ayın ilk günüyle, 'yıl' olanlar yılın ilk günüyle konumlanır.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

import config
from common import RAW, MissingData

REQUIRED = ["event_id", "date", "date_precision", "actor", "target", "move_code", "verification"]


def load_events(raw_dir=RAW) -> pd.DataFrame:
    path = Path(raw_dir) / "chronology" / "key_events.csv"
    if not path.exists():
        raise MissingData(f"Kronoloji dosyası yok: {path}")
    ev = pd.read_csv(path, dtype=str)
    miss = [c for c in REQUIRED if c not in ev.columns]
    if miss:
        raise KeyError(f"key_events.csv eksik sütunlar: {miss}")
    def full(d: str) -> str:   # YYYY -> YYYY-01-01, YYYY-MM -> YYYY-MM-01
        d = str(d).strip()
        return d + "-01-01" if len(d) == 4 else d + "-01" if len(d) == 7 else d

    ev["when"] = pd.to_datetime(ev["date"].map(full), format="%Y-%m-%d", errors="coerce")
    bad = ev["when"].isna()
    if bad.any():
        raise ValueError(f"key_events.csv: tarih okunamayan olaylar: {list(ev.loc[bad, 'event_id'])}")
    if ev["event_id"].duplicated().any():
        raise ValueError("key_events.csv: yinelenen event_id var")
    ev["year"] = ev["when"].dt.year
    return ev


def events_dyad_year(ev: pd.DataFrame, years) -> pd.DataFrame:
    e = ev[ev["year"].between(min(years), max(years))]
    t = (e.groupby(["year", "actor", "target", "move_code"]).size()
         .unstack("move_code", fill_value=0).add_prefix("n_").reset_index()
         .rename(columns={"actor": "src", "target": "tgt"}))
    return t


def _overlap_share(start: dt.date, end: dt.date, year: int) -> float:
    y0, y1 = dt.date(year, 1, 1), dt.date(year, 12, 31)
    lo, hi = max(start, y0), min(end, y1)
    return max((hi - lo).days + 1, 0) / ((y1 - y0).days + 1)


def regimes(ev: pd.DataFrame, years, today: dt.date | None = None) -> pd.DataFrame:
    today = today or dt.date.today()
    when = dict(zip(ev["event_id"], ev["when"].dt.date))
    rows = []
    for name, r in config.MODEL_REGIMES.items():
        if r["start"] not in when or (r["end"] and r["end"] not in when):
            raise KeyError(f"Rejim {name}: olay kimliği kronolojide yok ({r['start']}, {r['end']})")
        start = when[r["start"]]
        end = when[r["end"]] if r["end"] else today
        for y in years:
            rows.append({"year": y, "src": r["src"], "tgt": r["tgt"], "regime": name,
                         "share": round(_overlap_share(start, end, y), 4),
                         "open_ended": r["end"] is None})
    return pd.DataFrame(rows)
