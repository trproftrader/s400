"""S-400 / F-35 oyun modeli için veri toplar ve parametre göstergelerini (proxy) üretir.

Kullanım:
    python collect_model_data.py                         # 2000-END_YEAR, internetten çek
    python collect_model_data.py --start 2005 --end 2025
    python collect_model_data.py --offline               # yalnızca önbellek ve yerel dosyalar
    python collect_model_data.py --skip comtrade_gas     # bir kaynağı atla
    python collect_model_data.py --refresh               # önbelleği yok say, yeniden indir
    python collect_model_data.py --with-events           # panele POLECAT olay verisini de ekle
    python collect_model_data.py --rebuild-panel         # yalnızca ikili paneli yeniden kur

Önbellek: indirilen veriler config.MODEL_CACHE_DAYS (30) gün boyunca yeniden indirilmez.
Her isteğin süresi sınırlıdır; bir kaynak art arda iki kez yanıt vermezse atlanır ve
varsa eski önbellek kullanılır. İlerleme ekrana anında yazılır.

Girdiler:
    Dünya Bankası WDI (otomatik)              -> data/raw/wdi/
    UN Comtrade gaz, HS 271121/271111 (oto.)  -> data/raw/gas/
    Elle tablolar (EPDK gaz, turizm, TÜİK enerji ithalatı)          -> data/raw/manual/   (yoksa şablon yazılır)
    Kilit kararlar kronolojisi                -> data/raw/chronology/key_events.csv
    İkili panel (ticaret, enerji, SIPRI,      -> betik kendisi kurar: build_vector + build_dyad_db
    ATOP, BM)                                    (ATOP/SIPRI ham dosyaları data/raw/ altında olmalı)

Çıktılar (data/processed/model/):
    dyad_panel.sqlite       Temiz ikili panel (status etiketli); vector/ ara çıktıları
    country_year.csv        WDI göstergeleri (year, iso3, indicator, value)
    gas_flows.csv           Comtrade gaz akışları, iki beyan ayrı
    events_dyad_year.csv    Kronolojiden yıllık hamle sayıları
    regimes.csv             Yaptırım/dışlama rejimlerinin yıllık yürürlük oranı
    model_params.csv        Parametre göstergeleri: year, param, proxy, value, unit, direction,
                            source, status
    collection_report.txt   Hangi kaynak çalıştı, her göstergenin kapsamı

Parametreler (modelde): K statükonun Türkiye'ye maliyeti, B F-35/ABD bağının değeri,
P Rusya'nın verebileceği ceza, kappa Rusya'nın cezalandırma maliyeti, p ABD taahhüdünün
güvenilirliği, W Rusya'nın S-400'ün Türkiye'de kalmasından kazancı.
direction: '+' gösterge artınca parametre artar, '-' azalır, '?' yön kuramsal olarak belirsiz.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import traceback
from datetime import datetime

import numpy as np
import pandas as pd

import config
from common import PROCESSED, RAW, MissingData
from sources import comtrade_gas, congress_bills, key_events, manual_tables, wdi

OUT = PROCESSED / "model"
PARAM_COLS = ["year", "param", "proxy", "value", "unit", "direction", "source", "status"]


# ---------------------------------------------------------------- ikili panel
PANEL_DB = OUT / "dyad_panel.sqlite"
VECTOR_DIR = OUT / "vector"


def _panel_info(db) -> dict:
    if not db.exists():   # sqlite3.connect yoksa boş dosya oluşturur; önce kontrol et
        return {}
    try:
        with sqlite3.connect(db) as con:
            return pd.read_sql("select * from build_info", con).iloc[0].to_dict()
    except Exception:
        return {}


def ensure_dyad_panel(years, offline=False, refresh=False, with_events=False, log=None, rebuild=False):
    """İkili paneli (ticaret, enerji, SIPRI, ATOP, BM) gerekirse kendisi kurar ve döndürür.

    Yeniden kurulum koşulları: veritabanı yok, MODEL_CACHE_DAYS'ten eski, istenen yılları
    kapsamıyor, olay modülü isteği değişmiş ya da --refresh verilmiş.
    Kurulum: build_vector.build() -> data/processed/model/vector/, ardından build_dyad_db.build_db()
    -> data/processed/model/dyad_panel.sqlite. data/processed/ altındaki mevcut dosyalarınıza dokunmaz.
    POLECAT varsayılan olarak dahil edilmez (dosyaları çok büyük); --with-events ile eklenir.
    """
    from build_dyad_db import build_db
    import build_vector
    from sources import REGISTRY
    from sources._http import fresh

    log = log if log is not None else []
    info = _panel_info(PANEL_DB)
    reasons = []
    if refresh or rebuild:
        reasons.append("--refresh" if refresh else "--rebuild-panel")
    if not PANEL_DB.exists():
        reasons.append("veritabanı yok")
    elif not info:
        reasons.append("veritabanı geçersiz ya da eski biçimde")
    elif not fresh(PANEL_DB, getattr(config, "MODEL_CACHE_DAYS", 30)):
        reasons.append("önbellek süresi doldu")
    if info and (int(info.get("start", 9999)) > min(years) or int(info.get("end", 0)) < max(years)):
        reasons.append(f"yıllar kapsanmıyor ({info.get('start')}-{info.get('end')})")
    if info and bool(info.get("with_events", False)) != with_events:
        reasons.append("olay modülü tercihi değişti")
    if offline and reasons and PANEL_DB.exists() and not (refresh or rebuild):
        log.append(f"           panel yeniden kurulmadı (--offline); mevcut sürüm: {reasons}")
        reasons = []

    if reasons:
        sources = [s for s in REGISTRY if s != "polecat"] + (["polecat"] if with_events else [])
        print(f"İkili panel kuruluyor ({', '.join(reasons)}); kaynaklar: {', '.join(sources)}",
              file=sys.stderr, flush=True)
        build_vector.build(years, sources, raw_dir=RAW, out_dir=VECTOR_DIR, offline=offline)
        wide = pd.read_csv(VECTOR_DIR / "dyad_vector_wide.csv")
        long = pd.read_csv(VECTOR_DIR / "dyad_vector_long.csv")
        if long.empty:
            raise MissingData("build_vector hiçbir kaynaktan veri üretemedi; data/raw klasörlerini kontrol edin "
                              f"({VECTOR_DIR / 'coverage.csv'})")
        summary = build_db(wide, long, PANEL_DB, meta={"with_events": with_events,
                                                       "sources": ",".join(sources)})
        log.append(f"           panel kuruldu: {summary['strict_columns']} değişken, "
                   f"{summary['issues']} kalite notu ({PANEL_DB.name})")
    else:
        log.append(f"           panel önbellekten: {PANEL_DB.name} ({info.get('built_at', '?')})")

    with sqlite3.connect(PANEL_DB) as con:
        panel = pd.read_sql("select * from panel_directed", con)
        issues = pd.read_sql("select * from quality_issues", con)
        status = pd.read_sql("select year, src, tgt, variable, status from observations where status in "
                             "('observed','structural_zero','mirror','derived')", con)
    for _, r in issues.iterrows():
        if "family" in r:
            log.append(f"           kalite notu [{r['family']}]: {r['issue']}")
    return panel, status


def dyad_series(panel: pd.DataFrame, src: str, tgt: str, col: str) -> pd.Series:
    if col not in panel.columns:
        return pd.Series(dtype=float)
    s = panel[(panel["src"] == src) & (panel["tgt"] == tgt)].set_index("year")[col]
    return s.dropna().astype(float)


def dyad_status(status: pd.DataFrame, src: str, tgt: str, col: str) -> pd.Series:
    """Paneldeki her hücrenin durumu (observed, mirror, derived...); gösterge satırına taşınır."""
    if status is None or len(status) == 0:
        return pd.Series(dtype=str)
    m = (status["src"] == src) & (status["tgt"] == tgt) & (status["variable"] == col)
    return status[m].drop_duplicates("year").set_index("year")["status"]


# ---------------------------------------------------------------- parametre göstergeleri
class Params:
    def __init__(self):
        self.rows, self.notes = [], []

    def add(self, param, proxy, series, unit, direction, source, status):
        if series is None or len(series) == 0:
            return
        st = status if isinstance(status, pd.Series) else pd.Series(status, index=series.index)
        for y, v in series.items():
            if pd.notna(v):
                self.rows.append((int(y), param, proxy, float(v), unit, direction, source, st.get(y, "")))

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows, columns=PARAM_COLS).sort_values(["param", "proxy", "year"])
        df.attrs["notes"] = self.notes
        return df


def build_params(cy, panel, pstat, gas, gas_manual, tourism, ev_dy, reg, energy=None, cong=None) -> pd.DataFrame:
    P = Params()
    wdi_s = lambda iso, ind: (cy[(cy["iso3"] == iso) & (cy["indicator"] == ind)].set_index("year")["value"]
                              if cy is not None and not cy.empty else pd.Series(dtype=float))
    reg_s = lambda name: (reg[reg["regime"] == name].set_index("year")["share"]
                          if reg is not None and not reg.empty else pd.Series(dtype=float))

    # K: statükonun (S-400'ü tutmanın) Türkiye'ye maliyeti
    P.add("K", "tur_reserves_months_imports", wdi_s("TUR", "FI.RES.TOTL.MO"), "ay", "-", "WDI", "observed")
    P.add("K", "tur_inflation", wdi_s("TUR", "FP.CPI.TOTL.ZG"), "%", "+", "WDI", "observed")
    P.add("K", "tur_current_account_gdp", wdi_s("TUR", "BN.CAB.XOKA.GD.ZS"), "% GSYH", "-", "WDI", "observed")
    # WDI TM.VAL.FUEL.ZS.UN kullanılmıyor: Comtrade'de Türkiye'nin ham petrol ve gaz ithalatı gizli veri
    # olduğundan seri gerçek payın yaklaşık %40'ını gösteriyor (2007/2008 kırılması). Yerine TÜİK fasıl 27.
    es, es_status, es_notes = energy_share(energy)
    P.add("K", "tur_energy_import_share", es, "% mal ithalatı", "+", "TÜİK fasıl 27 (elle)", es_status)
    P.notes += es_notes
    P.add("K", "us_caatsa_active", reg_s("us_caatsa_on_tur"), "yıl oranı", "+", "kronoloji", "derived")
    P.add("K", "us_f35_exclusion_active", reg_s("us_f35_exclusion"), "yıl oranı", "+", "kronoloji", "derived")

    # B: F-35 ve ABD savunma bağının değeri
    P.add("B", "us_share_tur_arms_imports", dyad_series(panel, "USA", "TUR", "arms_share_of_recipient"),
          "oran", "+", "SIPRI", dyad_status(pstat, "USA", "TUR", "arms_share_of_recipient"))
    P.add("B", "us_to_tur_tiv_3yr", dyad_series(panel, "USA", "TUR", "arms_tiv_3yr"), "TIV", "+", "SIPRI",
          dyad_status(pstat, "USA", "TUR", "arms_tiv_3yr"))
    P.add("B", "tur_milex_gdp", wdi_s("TUR", "MS.MIL.XPND.GD.ZS"), "% GSYH", "+", "WDI (SIPRI)", "observed")

    # P: Rusya'nın Türkiye'ye verebileceği cezanın büyüklüğü (Türkiye'nin bağımlılığı)
    P.add("P", "rus_share_tur_imports", dyad_series(panel, "RUS", "TUR", "trade_share_of_importer_imports"),
          "oran", "+", "IMF IMTS", dyad_status(pstat, "RUS", "TUR", "trade_share_of_importer_imports"))
    gs, gs_status, gs_reason = gas_share(gas_manual, gas)
    P.add("P", "rus_gas_share_tur", gs, "oran", "+", "EPDK (elle) / Comtrade", gs_status)
    if gs_reason:
        P.notes.append(f"rus_gas_share_tur: {gs_reason}")
    P.add("P", "rus_tourist_share_tur", tourist_share(tourism, "RUS"), "oran", "+",
          "Kültür ve Turizm Bak. (elle)", "observed")
    P.add("P", "ru_sanctions_active", reg_s("ru_sanctions_on_tur"), "yıl oranı", "+", "kronoloji (emsal)",
          "derived")

    # kappa: Rusya'nın Türkiye'yi cezalandırma maliyeti (Rusya'nın Türkiye'ye bağımlılığı)
    rus_gdp = wdi_s("RUS", "NY.GDP.MKTP.CD")
    for src, tgt, proxy in (("RUS", "TUR", "rus_to_tur_flow_over_rus_gdp"),
                            ("TUR", "RUS", "tur_to_rus_flow_over_rus_gdp")):
        f = dyad_series(panel, src, tgt, "trade_flow_best_usd")
        P.add("kappa", proxy, (f / rus_gdp).dropna(), "oran", "+", "IMF IMTS / WDI",
              dyad_status(pstat, src, tgt, "trade_flow_best_usd"))

    # p: ABD'nin taahhüdünü yerine getirme olasılığı
    # Kronolojinin kapsadığı yıllarda olay yoksa sayı 0'dır (eksik değil)
    if ev_dy is not None and not ev_dy.empty:
        span = range(int(ev_dy["year"].min()), int(ev_dy["year"].max()) + 1)
        us_ev = (ev_dy[(ev_dy["src"] == "USA") & (ev_dy["tgt"] == "TUR")].set_index("year")
                 .filter(like="n_").reindex(span, fill_value=0))
        event_proxies = [("n_U_SIGNAL", "us_executive_positive_signals", "+"),
                         ("n_U_REWARD", "us_rewards", "+")]
        if cong is None or cong.empty:   # Kongre verisi yoksa kronolojideki yasama olaylarına geri dön
            event_proxies.insert(0, ("n_U_LEGISLATE", "us_congress_restrictive_acts", "-"))
        for col, proxy, d in event_proxies:
            if col in us_ev.columns:
                P.add("p", proxy, us_ev[col], "olay sayısı", d, "kronoloji", "derived")

    # p (Kongre): Türkiye'ye kısıtlayıcı tasarıların eş sponsor ağırlıklı toplamı (-) ve destekleyici (+)
    if cong is not None and not cong.empty:
        # Tasarıların çoğu Kongre döneminin ilk (tek) yılında sunulur: yıllık sayım testere dişi yapar.
        # İki yıllık hareketli ortalama (t, t-1) her yıla bir Kongre döneminin tamamını gösterir.
        c = cong.set_index("year").sort_index()
        for col, proxy, d in (("restrictive_weight", "us_congress_restrictive_weight", "-"),
                              ("supportive_weight", "us_congress_supportive_weight", "+")):
            P.add("p", proxy, c[col].rolling(2, min_periods=1).mean(), "ağırlıklı tasarı, 2 yıllık ort.", d,
                  "congress.gov", "derived")

    # W: Rusya için S-400'ün Türkiye'de kalmasının değeri (tercih yakınlığı göstergeleri)
    for other in ("RUS", "USA"):
        P.add("W", f"un_dist_tur_{other.lower()}", dyad_series(panel, "TUR", other, "un_ideal_dist"),
              "ideal nokta farkı", "?", "Bailey-Strezhnev-Voeten", dyad_status(pstat, "TUR", other, "un_ideal_dist"))
    return P.frame()


def energy_share(manual: pd.DataFrame) -> tuple[pd.Series, pd.Series, list[str]]:
    """Fasıl 27 ithalatının toplam ithalattaki payı (%), TÜİK. Her yıl için pay ve payda aynı ticaret
    sisteminden alınır; GTS varsa GTS, yoksa OTS. İki sistemin örtüştüğü yıllardaki fark notlara yazılır."""
    notes = []
    if manual is None or manual.empty:
        return pd.Series(dtype=float), pd.Series(dtype=str), ["tur_energy_import_share: energy_imports_manual.csv boş"]
    shares = {}
    for sysname in ("GTS", "OTS"):
        m = manual[manual["system"] == sysname].pivot_table(index="year", columns="item",
                                                            values="imports_usd", aggfunc="sum")
        if {"HS27", "TOTAL"} <= set(m.columns):
            shares[sysname] = (m["HS27"] / m["TOTAL"] * 100).dropna()
            lone = m.index[m["HS27"].notna() & m["TOTAL"].isna()]
        elif not m.empty:
            lone = m.index
        else:
            continue
        if len(lone):
            notes.append(f"tur_energy_import_share: {sysname} için {min(lone)}–{max(lone)} yıllarında "
                         "HS27 ya da TOTAL satırı eksik; bu yıllar hesaplanmadı")
    if not shares:
        return pd.Series(dtype=float), pd.Series(dtype=str), [
            "tur_energy_import_share: hiçbir sistemde HS27 ve TOTAL birlikte yok"]
    gts, ots = shares.get("GTS", pd.Series(dtype=float)), shares.get("OTS", pd.Series(dtype=float))
    both = gts.index.intersection(ots.index)
    for y in both:
        notes.append(f"tur_energy_import_share {y}: GTS %{gts[y]:.2f}, OTS %{ots[y]:.2f} "
                     f"(fark {gts[y] - ots[y]:+.2f} puan; GTS kullanıldı)")
    ots_only = ots[~ots.index.isin(gts.index)]
    out = pd.concat([gts, ots_only]).sort_index()
    status = pd.concat([pd.Series("observed", index=gts.index),
                        pd.Series("observed_ots", index=ots_only.index)]).sort_index()
    return out, status, notes


def gas_share(manual: pd.DataFrame, gas: pd.DataFrame) -> tuple[pd.Series, pd.Series, str]:
    """Rusya'nın Türkiye gaz ithalatındaki payı, her yılın kaynağı ve (hesaplanamazsa) nedeni.
    EPDK hacmi (elle) varsa o (status=observed); olmayan yıllarda Comtrade değer payı
    (Türkiye beyanı, boru hattı gazı HS 271121; payda = Türkiye'nin dünyadan gaz ithalatı)."""
    out, status, reason = pd.Series(dtype=float), pd.Series(dtype=str), ""
    if manual is not None and not manual.empty:
        m = manual[manual["importer"] == "TUR"].pivot_table(index="year", columns="supplier",
                                                            values="volume_bcm", aggfunc="sum")
        if {"RUS", "TOTAL"} <= set(m.columns):
            out = (m["RUS"] / m["TOTAL"]).dropna()
            status = pd.Series("observed", index=out.index)
        else:
            reason = f"elle tabloda RUS ve TOTAL satırları birlikte yok (tedarikçiler: {sorted(m.columns)}); "
    if gas is not None and not gas.empty:
        g = gas[(gas["importer"] == "TUR") & (gas["basis"] == "importer_reported")
                & (gas["hs"].astype(str) == "271121")]
        v = g.pivot_table(index="year", columns="supplier", values="value_usd", aggfunc="sum")
        if {"RUS", "WLD"} <= set(v.columns):
            ct = (v["RUS"] / v["WLD"]).dropna()
            ct = ct[~ct.index.isin(out.index)]
            out = pd.concat([out, ct]).sort_index()
            status = pd.concat([status, pd.Series("comtrade_value_share", index=ct.index)]).sort_index()
        else:
            tr = gas[gas["importer"] == "TUR"]
            reason += ("Comtrade: Türkiye beyanında HS 271121 için RUS ve WLD birlikte yok. "
                       f"Gelen tedarikçiler: {sorted(g['supplier'].unique()) or '-'}; "
                       f"Türkiye ithalatındaki HS kodları: {sorted(tr['hs'].astype(str).unique()) or '-'}; "
                       f"beyan türleri: {sorted(tr['basis'].unique()) or '-'} "
                       "(ayrıntı: data/processed/model/gas_flows.csv)")
    elif not reason:
        reason = "Comtrade gaz verisi yok"
    # Pay en az bir kaynaktan hesaplandıysa neden bildirilmez (yalnızca tamamen eksikse)
    return out, status, ("" if len(out) else reason.strip())


def tourist_share(t: pd.DataFrame, origin: str) -> pd.Series:
    if t is None or t.empty:
        return pd.Series(dtype=float)
    m = t[t["destination"] == "TUR"].pivot_table(index="year", columns="origin", values="arrivals",
                                                 aggfunc="sum")
    if not {origin, "TOTAL"} <= set(m.columns):
        return pd.Series(dtype=float)
    return (m[origin] / m["TOTAL"]).dropna()


# ---------------------------------------------------------------- rapor
def coverage(params: pd.DataFrame) -> pd.DataFrame:
    if params.empty:
        return pd.DataFrame()
    return (params.groupby(["param", "proxy"])
            .agg(first_year=("year", "min"), last_year=("year", "max"), n=("year", "size"),
                 status=("status", lambda s: ", ".join(f"{k}:{v}" for k, v in s.value_counts().items())))
            .reset_index())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=config.MODEL_START_YEAR)
    ap.add_argument("--end", type=int, default=config.END_YEAR)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="önbelleği yok say, yeniden indir ve paneli yeniden kur")
    ap.add_argument("--rebuild-panel", action="store_true",
                    help="yalnızca ikili paneli yeniden kur (ör. data/raw/sipri'ye dosya ekledikten sonra)")
    ap.add_argument("--with-events", action="store_true",
                    help="panele POLECAT olay verisini de ekle (büyük dosyalar indirilir)")
    ap.add_argument("--skip", nargs="*", default=[], choices=["wdi", "comtrade_gas", "panel", "congress"])
    a = ap.parse_args(argv)
    years = list(range(a.start, a.end + 1))
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Veri toplanıyor ({a.start}-{a.end}). İlk çalıştırma birkaç dakika sürebilir; "
          "sonrakiler önbellekten gelir.", file=sys.stderr, flush=True)
    log = [f"collect_model_data.py  {datetime.now():%Y-%m-%d %H:%M}  yıllar {a.start}-{a.end}"
           f"{'  (offline)' if a.offline else ''}", ""]

    def step(name, fn):
        try:
            res = fn()
            log.append(f"[tamam]  {name}")
            return res
        except MissingData as exc:
            log.append(f"[eksik]  {name}: {exc}")
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            log.append(f"[HATA]   {name}: {exc.__class__.__name__}: {exc}")
        return None

    cy = None
    if "wdi" not in a.skip:
        res = step("WDI (Dünya Bankası)", lambda: wdi.load(years, RAW, a.offline, a.refresh))
        if res:
            cy, notes = res
            log += [f"           {n}" for n in notes]
            cy.to_csv(OUT / "country_year.csv", index=False)
    gas = None
    if "comtrade_gas" not in a.skip:
        gas = step("Comtrade gaz (HS 271121/271111)", lambda: comtrade_gas.load(years, RAW, a.offline, a.refresh))
        if gas is not None:
            gas.to_csv(OUT / "gas_flows.csv", index=False)

    cong = None
    if "congress" not in a.skip:
        res = step("ABD Kongresi Türkiye tasarıları (congress.gov)",
                   lambda: congress_bills.load(years, RAW, a.offline, a.refresh))
        if res:
            bills, cong, notes = res
            log += [f"           {n}" for n in notes]
            bills.to_csv(OUT / "congress_bills.csv", index=False)
            cong.to_csv(OUT / "congress_yearly.csv", index=False)

    manual = {}
    for name in manual_tables.TABLES:
        df, warns = manual_tables.load(name, years, RAW)
        manual[name] = df
        log.append(f"[elle]   {name}: {len(df)} satır" + ("" if not warns else " — " + "; ".join(warns)))

    ev = step("Kronoloji (key_events.csv)", lambda: key_events.load_events(RAW))
    ev_dy = reg = None
    if ev is not None:
        ev_dy = key_events.events_dyad_year(ev, years)
        reg = key_events.regimes(ev, years)
        ev_dy.to_csv(OUT / "events_dyad_year.csv", index=False)
        reg.to_csv(OUT / "regimes.csv", index=False)
        unverified = ev[~ev["verification"].str.startswith("doğrulandı")]
        if len(unverified):
            log.append(f"           teyit bekleyen olaylar: {', '.join(unverified['event_id'])}")

    res = None
    if "panel" not in a.skip:
        panel_log = []
        res = step("İkili panel (ticaret, enerji, SIPRI, ATOP, BM)",
                   lambda: ensure_dyad_panel(years, a.offline, a.refresh, a.with_events, panel_log,
                                             rebuild=a.rebuild_panel))
        log += panel_log
    panel, pstat = res if res else (pd.DataFrame(columns=["year", "src", "tgt"]), None)

    params = build_params(cy, panel, pstat, gas, manual["gas_imports_manual.csv"],
                          manual["tourism_arrivals_manual.csv"], ev_dy, reg,
                          manual["energy_imports_manual.csv"], cong)
    notes = params.attrs.get("notes", [])
    params = params[params["year"].between(a.start, a.end)]
    params.attrs["notes"] = notes
    params.to_csv(OUT / "model_params.csv", index=False)

    cov = coverage(params)
    log += ["", "Gösterge kapsamı:", cov.to_string(index=False) if not cov.empty else "  (gösterge yok)"]
    expected = {"tur_current_account_gdp": "WDI BN.CAB.XOKA.GD.ZS",
                "tur_milex_gdp": "WDI MS.MIL.XPND.GD.ZS",
                "us_share_tur_arms_imports": "SIPRI toplam ithalat tablosu (data/raw/sipri/, adında ülke olmayan)",
                "rus_gas_share_tur": "Comtrade gaz ya da gas_imports_manual.csv",
                "rus_tourist_share_tur": "tourism_arrivals_manual.csv",
                "tur_energy_import_share": "energy_imports_manual.csv (TÜİK fasıl 27 ve toplam ithalat)"}
    absent = [f"{k} <- {v}" for k, v in expected.items() if k not in set(params["proxy"])]
    if "panel" in a.skip:
        log += ["", "UYARI: --skip panel verildi; ikili göstergeler (SIPRI, IMF ticaret, BM oyları) bu çalıştırmada",
                "       yok. κ ve W hesaplanmadı, B ve P eksik. Kalibrasyon için panel atlanmadan çalıştırın",
                "       (mevcut dyad_panel.sqlite güncelse yeniden kurulmaz, yalnızca okunur)."]
        dyadic = {"us_share_tur_arms_imports", "rus_share_tur_imports"}
        absent = [x for x in absent if x.split(" <- ")[0] not in dyadic]
    if absent:
        log += ["", "Eksik göstergeler ve gereken kaynak:"] + [f"  {x}" for x in absent]
    notes = params.attrs.get("notes", [])
    if notes:
        log += ["", "Göstergelere ilişkin notlar (hesaplanamama nedenleri, seri birleştirme farkları):"] + [
            f"  {x}" for x in notes]
    missing_params = sorted({"K", "B", "P", "kappa", "p", "W"} - set(params["param"]))
    if missing_params:
        log.append(f"\nHiç göstergesi olmayan parametreler: {missing_params}")
    (OUT / "collection_report.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))
    print(f"\nÇıktılar: {OUT}")
    return params


if __name__ == "__main__":
    main()
