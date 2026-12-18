"""Kaynak modüllerinin paylaştığı küçük yardımcılar."""
from __future__ import annotations

from typing import Sequence

import pandas as pd

import config
from common import find_column, name_to_iso


def col(df: pd.DataFrame, source: str, role: str, candidates: Sequence[str],
        required: bool = True) -> str | None:
    """Önce config.COLUMN_OVERRIDES, sonra aday isimler."""
    override = config.COLUMN_OVERRIDES.get(source, {}).get(role)
    if override:
        if override not in df.columns:
            raise KeyError(f"[{source}] COLUMN_OVERRIDES '{override}' sütunu dosyada yok.")
        return override
    return find_column(df, candidates, required=required, what=f"[{source}] {role}")


def to_iso_series(s: pd.Series) -> pd.Series:
    """ISO3 kodu ya da ülke adı içeren bir sütunu dörtlü ISO3 kodlarına çevirir."""
    return s.map(name_to_iso)
