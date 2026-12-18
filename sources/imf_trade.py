"""IMF ikili mal ticareti (IMTS, eski adıyla DOTS).

Erişim: ücretsiz, anahtar gerektirmez (IMF SDMX 3.0 API).
Önemli: IMF 2025'te veri portalını yeniledi; boyut ve gösterge kodlarını ilk çalıştırmada
doğrulayın:

    python -m sources.imf_trade --describe

API çalışmazsa elle yedek: data/raw/trade/trade_manual.csv
    reporter, partner, year, exports_usd, imports_usd[, total_exports_usd, total_imports_usd]

Özellikler (yönlü, src = raporlayan):
    exports_usd, imports_usd, log_trade (log(1+ihracat+ithalat)), export_share, import_share
"""
from __future__ import annotations

import argparse
import io
import re
import sys

import numpy as np
import pandas as pd

import config
from common import COUNTRIES, RAW, LONG_COLS, MissingData, find_files, keep_quad, read_any, to_long
from ._util import col, to_iso_series

CSV_ACCEPT = "application/vnd.sdmx.data+csv;version=2.0.0"


def _structure_json(references: str) -> dict:
    import requests

    url = f"{config.IMF_BASE}/structure/dataflow/{config.IMF_AGENCY}/{config.IMF_DATAFLOW}/+"
    r = requests.get(url, params={"references": references},
                     headers={"Accept": "application/json"}, timeout=120)
    r.raise_for_status()
    return r.json()


def _label(name) -> str:
    if isinstance(name, dict):
        return str(name.get("en") or next(iter(name.values()), ""))
    return str(name or "")


def _codelists(doc: dict) -> dict[str, dict[str, str]]:
    """Yapı belgesindeki tüm kod listelerini {liste_id: {kod: etiket}} olarak döndürür."""
    out: dict[str, dict[str, str]] = {}

    def walk(node):
        if isinstance(node, dict):
            codes = node.get("codes")
            if isinstance(codes, list) and "id" in node:
                out[node["id"]] = {c["id"]: _label(c.get("name") or c.get("names"))
                                   for c in codes if isinstance(c, dict) and "id" in c}
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(doc)
    return out


def _structure_dims(doc: dict | None = None) -> list[str]:
    """Veri yapısındaki boyut kimliklerini sırasıyla döndürür."""
    if doc is None:
        doc = _structure_json("datastructure")
    dims: list[tuple[int, str]] = []

    def walk(node):
        if isinstance(node, dict):
            if "dimensionList" in node and isinstance(node["dimensionList"], dict):
                for i, d in enumerate(node["dimensionList"].get("dimensions", [])):
                    dims.append((d.get("position", i), d["id"]))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(doc)
    return [d for _, d in sorted(set(dims))]


def describe() -> None:
    doc = _structure_json("descendants")
    dims = _structure_dims(doc)
    print("IMTS boyutları (anahtar sırası):", dims)
    ok = all(v in dims for v in config.IMF_DIMS.values())
    print(f"  config.IMF_DIMS {'eşleşiyor ✓' if ok else 'EŞLEŞMİYOR ✗'}: {config.IMF_DIMS}")

    lists = _codelists(doc)
    if not lists:
        print("Kod listeleri yanıtta yok; IMF portalındaki IMTS sayfasından kontrol edin.")
        return
    all_codes = {k: v for cl in lists.values() for k, v in cl.items()}
    print("\nconfig.IMF_CODES kontrolü:")
    for role, code in config.IMF_CODES.items():
        label = all_codes.get(code)
        print(f"  {role:8s} {code:12s} {'✓ ' + label if label else '✗ bulunamadı'}")

    print("\nİhracat/ithalat gösterge adayları:")
    for cl_id, cl in lists.items():
        if "INDICATOR" in cl_id.upper():
            for k, v in cl.items():
                if k.upper().startswith(("XG", "MG")) or re.search(r"export|import", v, re.I):
                    print(f"  {k:20s} {v}")
    print("\nDünya toplamı adayları:")
    for cl_id, cl in lists.items():
        if re.search(r"COUNTRY|AREA", cl_id, re.I):
            for k, v in cl.items():
                if re.fullmatch(r"\s*world\s*", v, re.I) or k.upper() in ("W00", "G001", "W1", "WLD"):
                    print(f"  {k:10s} {v}   (liste: {cl_id})")


# Gerçek testlerle belirlendi (Aralık 2026):
#  - Tam belirtilmiş tek seri ~1 sn'de gelir; karşı taraf için '*' joker çok yavaştır.
#  - SDMX 3.0'ın c[TIME_PERIOD] filtresi boş döner; SDMX 2.1'in startPeriod/endPeriod'u çalışır.
#  - OBS_VALUE doğrudan ABD doları cinsindendir (SCALE=6 yalnızca görüntüleme özniteliği).
HEADERS = {"Accept": "application/vnd.sdmx.data+csv;version=1.0.0",
           "User-Agent": "dyad-vector-research/0.1 (academic)"}
MAX_SECONDS = 30  # tek bir isteğin toplam süre sınırı


def _request_csv(dims, reporter: str, indicator: str, partner: str, years) -> pd.DataFrame:
    """Tam belirtilmiş tek seri, SDMX 2.1 uç noktası, sunucu tarafında yıl filtresi."""
    import time

    import requests

    wanted = {
        config.IMF_DIMS["reporter"]: reporter,
        config.IMF_DIMS["indicator"]: indicator,
        config.IMF_DIMS["partner"]: partner,
        config.IMF_DIMS["freq"]: config.IMF_CODES["annual"],
    }
    key = ".".join(wanted.get(d, "") for d in dims)
    url = f"{config.IMF_BASE_21}/data/{config.IMF_AGENCY},{config.IMF_DATAFLOW}/{key}"
    params = {"startPeriod": min(years), "endPeriod": max(years)}
    t0 = time.time()
    chunks: list[bytes] = []
    with requests.get(url, params=params, headers=HEADERS, timeout=(10, 20), stream=True) as r:
        if r.status_code == 404:      # SDMX'te 404 = "eşleşen veri yok"
            return pd.DataFrame()
        r.raise_for_status()
        for chunk in r.iter_content(1 << 16):
            chunks.append(chunk)
            if time.time() - t0 > MAX_SECONDS:
                raise TimeoutError(f"{key}: {MAX_SECONDS} sn içinde tamamlanmadı")
    text = b"".join(chunks).decode("utf-8", errors="replace")
    if not text.strip():
        return pd.DataFrame()
    raw = pd.read_csv(io.StringIO(text))
    raw.columns = [str(c).split(":")[0].split("[")[0].strip() for c in raw.columns]
    if "TIME_PERIOD" in raw.columns:  # yapı/öznitelik satırlarını at
        raw = raw[raw["TIME_PERIOD"].notna() & raw["OBS_VALUE"].notna()]
    return raw


def _fetch_api(years, raw_dir=RAW) -> pd.DataFrame:
    dims = _structure_dims()
    missing = [d for d in config.IMF_DIMS.values() if d not in dims]
    if missing:
        raise KeyError(f"IMF boyutları eşleşmedi: {missing}. Gerçek boyutlar: {dims}")

    import time

    jobs = [(r, i, p) for r in COUNTRIES
            for i in (config.IMF_CODES["exports"], config.IMF_CODES["imports"])
            for p in [*COUNTRIES, config.IMF_CODES["world"]] if p != r]
    parts = []
    for n, (reporter, indicator, partner) in enumerate(jobs, 1):
        t0 = time.time()
        part = _request_csv(dims, reporter, indicator, partner, years)
        print(f"  [imf_trade] {n:2d}/{len(jobs)} {reporter}->{partner} {indicator}: "
              f"{len(part)} yıl, {time.time() - t0:.1f} sn", file=sys.stderr)
        parts.append(part)
        time.sleep(0.2)
    raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if raw.empty:
        raise ValueError("IMF API boş yanıt döndürdü.")

    # Tanı için ham yanıtı sakla
    (raw_dir / "trade").mkdir(parents=True, exist_ok=True)
    raw.to_csv(raw_dir / "trade" / "_imf_last_response.csv", index=False)

    rep, par, ind = (config.IMF_DIMS[k] for k in ("reporter", "partner", "indicator"))
    need = [rep, par, ind, "TIME_PERIOD", "OBS_VALUE"]
    if any(c not in raw.columns for c in need):
        raise KeyError(f"IMF yanıtında beklenen sütunlar yok: {need}. Gelen: {list(raw.columns)}")
    raw["OBS_VALUE"] = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
    raw["year"] = pd.to_numeric(raw["TIME_PERIOD"].astype(str).str[:4], errors="coerce")
    raw["flow"] = raw[ind].map({config.IMF_CODES["exports"]: "exports_usd",
                                config.IMF_CODES["imports"]: "imports_usd"})
    raw["is_world"] = raw[par] == config.IMF_CODES["world"]
    wide = raw.pivot_table(index=[rep, par, "year"], columns="flow", values="OBS_VALUE",
                           aggfunc="sum").reset_index()
    totals = (raw[raw["is_world"]].pivot_table(index=[rep, "year"], columns="flow",
                                               values="OBS_VALUE", aggfunc="sum")
              .add_prefix("total_").reset_index())
    wide = wide[wide[par] != config.IMF_CODES["world"]].merge(totals, on=[rep, "year"], how="left")
    wide = wide.rename(columns={rep: "reporter", par: "partner"})
    if wide.empty or not {"exports_usd", "imports_usd"} & set(wide.columns):
        raise ValueError("IMF yanıtı işlendi ama ihracat/ithalat satırı çıkmadı; "
                         f"{raw_dir / 'trade' / '_imf_last_response.csv'} dosyasına bakın.")
    return wide


def _manual(raw_dir) -> pd.DataFrame:
    files = find_files(raw_dir / "trade", ["trade_manual*.csv"])
    if not files:
        raise MissingData(
            "IMF API'ye ulaşılamadı ve elle yedek dosya yok. "
            f"{raw_dir / 'trade'} içine trade_manual.csv koyun (sütunlar README'de)."
        )
    return read_any(files[0])


def load(years, raw_dir=RAW, offline=False) -> pd.DataFrame:
    df = None
    if not offline:
        try:
            df = _fetch_api(years, raw_dir)
        except Exception as exc:  # ağ, kod ya da biçim sorunu: yedeğe düş
            print(f"  [imf_trade] API başarısız ({exc.__class__.__name__}: {exc}); elle yedeğe geçiliyor.",
                  file=sys.stderr)
    if df is None:
        df = _manual(raw_dir)

    r = col(df, "imf_trade", "src", ["reporter", "country", "reporter_iso3"])
    p = col(df, "imf_trade", "tgt", ["partner", "counterpart_country", "partner_iso3"])
    y = col(df, "imf_trade", "year", ["year"])
    out = pd.DataFrame({"year": pd.to_numeric(df[y], errors="coerce"),
                        "src": to_iso_series(df[r]), "tgt": to_iso_series(df[p])})
    for c in ["exports_usd", "imports_usd", "total_exports_usd", "total_imports_usd"]:
        found = col(df, "imf_trade", c, [c], required=False)
        out[c] = pd.to_numeric(df[found], errors="coerce") if found else np.nan
    out = keep_quad(out.dropna(subset=["year"]), years)
    if out.empty:
        return pd.DataFrame(columns=LONG_COLS)
    out = out.groupby(["year", "src", "tgt"], as_index=False).first()
    out["log_trade"] = np.log1p(out[["exports_usd", "imports_usd"]].sum(axis=1, min_count=1))
    out["export_share"] = out["exports_usd"] / out["total_exports_usd"]
    out["import_share"] = out["imports_usd"] / out["total_imports_usd"]
    out = _add_flow(out)
    feats = ["exports_usd", "imports_usd", "log_trade", "export_share", "import_share",
             "flow_cif_usd", "log_flow", "flow_estimated", "mirror_gap"]
    return to_long(out, feats, prefix="trade_").dropna(subset=["value"])


def _reliable(country: str, year: int) -> bool:
    until = config.TRADE_RELIABLE_UNTIL.get(country)
    return until is not None and year <= until


def _add_flow(out: pd.DataFrame) -> pd.DataFrame:
    """Uzlaştırılmış A->B mal akışı (CIF), tahmin bayrağı ve ayna farkı ekler.

    flow_cif_usd   : B güvenilirse B'nin A'dan ithalat beyanı; değilse ve A güvenilirse
                     A'nın B'ye ihracat beyanı x CIF katsayısı; ikisi de değilse eldeki değer.
    flow_estimated : 1 = iki taraf da güvenilir raporlayıcı değil (değer IMF tahmini olabilir)
    mirror_gap     : log(B'nin A'dan ithalatı / A'nın B'ye ihracatı). Yıllar boyunca sabitse
                     değerlerden biri diğerinden türetilmiştir.
    """
    idx = out.set_index(["year", "src", "tgt"])
    exp, imp = idx["exports_usd"], idx["imports_usd"]
    flow, est, gap = [], [], []
    for y, a, b in zip(out["year"], out["src"], out["tgt"]):
        e_ab = exp.get((y, a, b), np.nan)      # A'nın beyanı: B'ye ihracat (FOB)
        i_ba = imp.get((y, b, a), np.nan)      # B'nin beyanı: A'dan ithalat (CIF)
        gap.append(np.log(i_ba / e_ab) if pd.notna(e_ab) and pd.notna(i_ba) and e_ab > 0 and i_ba > 0
                   else np.nan)
        if _reliable(b, y) and pd.notna(i_ba):
            flow.append(i_ba); est.append(0)
        elif _reliable(a, y) and pd.notna(e_ab):
            flow.append(e_ab * config.TRADE_CIF_FACTOR); est.append(0)
        else:
            flow.append(i_ba if pd.notna(i_ba) else e_ab * config.TRADE_CIF_FACTOR); est.append(1)
    out = out.copy()
    out["flow_cif_usd"], out["flow_estimated"], out["mirror_gap"] = flow, est, gap
    out["log_flow"] = np.log1p(out["flow_cif_usd"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true", help="IMTS boyutlarını yazdır")
    if ap.parse_args().describe:
        describe()
