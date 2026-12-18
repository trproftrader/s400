"""Başlangıç vektörünü oluşturur.

Kullanım:
    python build_vector.py                       # tüm kaynaklar, config'teki yıllar
    python build_vector.py --start 2015 --end 2023
    python build_vector.py --sources atop sipri unvotes
    python build_vector.py --offline             # hiçbir şey indirme, sadece data/raw kullan

Çıktılar (data/processed/):
    dyad_vector_long.csv   year, src, tgt, feature, value
    dyad_vector_wide.csv   her satır bir yönlü ikili-yıl, her sütun bir özellik
    coverage.csv           her özelliğin kapsadığı yıllar ve doluluk oranı
"""
from __future__ import annotations

import argparse
import sys
import traceback

import pandas as pd

import config
from common import LONG_COLS, PROCESSED, RAW, MissingData, directed_dyads
from sources import REGISTRY


def build(years, sources, raw_dir=RAW, out_dir=PROCESSED, offline=False) -> pd.DataFrame:
    parts, report = [], []
    for name in sources:
        mod = REGISTRY[name]
        print(f"-> {name}")
        try:
            df = mod.load(years, raw_dir=raw_dir, offline=offline)
            parts.append(df)
            status = "tamam" if len(df) else "UYARI: boş"
            report.append((name, status, f"{df['feature'].nunique()} özellik, {len(df)} satır"))
        except MissingData as exc:
            report.append((name, "eksik veri", str(exc)))
        except Exception as exc:  # bir kaynak bozulursa diğerleri devam etsin
            traceback.print_exc(file=sys.stderr)
            report.append((name, "HATA", f"{exc.__class__.__name__}: {exc}"))

    print("\nÖzet:")
    for name, status, msg in report:
        print(f"  {name:16s} {status:11s} {msg}")

    long = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=LONG_COLS)
    out_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(out_dir / "dyad_vector_long.csv", index=False)

    # Geniş tablo: tüm yönlü ikili-yıllar için iskelet, eksikler boş kalır
    grid = pd.MultiIndex.from_tuples(
        [(y, a, b) for y in years for a, b in directed_dyads()], names=["year", "src", "tgt"])
    wide = (long.pivot_table(index=["year", "src", "tgt"], columns="feature", values="value",
                             aggfunc="first")
            .reindex(grid).reset_index()) if not long.empty else grid.to_frame(index=False)
    wide.to_csv(out_dir / "dyad_vector_wide.csv", index=False)

    if not long.empty:
        cov = long.dropna(subset=["value"]).groupby("feature").agg(
            first_year=("year", "min"), last_year=("year", "max"), n=("value", "size"))
        cov["fill_rate"] = (cov["n"] / len(grid)).round(3)
        cov.to_csv(out_dir / "coverage.csv")
        print(f"\n{wide.shape[0]} satır x {wide.shape[1] - 3} özellik -> {out_dir}")
    return wide


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=config.START_YEAR)
    ap.add_argument("--end", type=int, default=config.END_YEAR)
    ap.add_argument("--sources", nargs="+", default=list(REGISTRY), choices=list(REGISTRY))
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    build(list(range(a.start, a.end + 1)), a.sources, offline=a.offline)


if __name__ == "__main__":
    main()
