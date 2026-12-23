"""2. adım: göstergeleri yıllık parametre değerlerine çevirme ve duyarlılık analizi.

Girdi : data/processed/model/model_params.csv   (collect_model_data.py çıktısı)
Çıktı : data/processed/model/param_index.csv     (her parametrenin 0-1 bileşik endeksi)
        data/processed/model/calibration.csv     (yıl bazında K*, K-K* marjı ve Monte Carlo payları)
        data/processed/model/calibration_report.txt

Yöntem (analitik anlatı kalibrasyonu, istatistiksel tahmin değil):
 1. Her gösterge 2000-2025 penceresinde min-max ile 0-1'e ölçeklenir; yönü '-' ise 1-x alınır.
    Enflasyon önce log(1+π/100) ile dönüştürülür (2022'nin %72'si diğer yılları ezmesin).
 2. Bir parametrenin endeksi, o yıl mevcut göstergelerin ağırlıklı ortalamasıdır (ağırlıklar
    mevcut göstergeler üzerinde yeniden normalize edilir).
 3. Endeks ödeme ölçeğine doğrusal eşlenir: X(t) = lo + (hi-lo)·I_X(t).
 4. Ölçek sınırları, ağırlıklar, L, m ve W'nin yönü Monte Carlo ile çekilir. Rapor edilen şey tek bir
    sayı değil, çekilişlerin ne kadarında K(t) > K*(t) olduğu (tehdit inandırıcı mı?).

Oyun (alt oyun yetkin denge, tam bilgi):
  K*   = P + (1-p)L - pB                      tek taraflı elden çıkarma tehdidi inandırıcı ⇔ K > K*
  Rusya rıza verir ⇔ tehdit inandırıcı  VEYA  m > W
  Türkiye sorar   ⇔ Rusya rıza verecek VE pB - (1-p)L > -K
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/processed/model")
PARAMS = ["K", "B", "P", "kappa", "p", "W"]
LOG_TRANSFORM = {"tur_inflation"}
# Taban ölçek aralıkları (lo, hi). K, B, P, kappa ve W'nin orta noktaları örnek kalibrasyona denk gelir.
# p: yazarın yargısı, 2019 için ~0.40 ve 2025 için ~0.60 (önceki sürüm: 0.45-0.75; bkz. robustness.py).
BASE_RANGE = {"K": (0.0, 4.0), "B": (6.0, 14.0), "P": (3.0, 9.0), "p": (0.37, 0.77),
              "kappa": (0.0, 4.0), "W": (1.0, 5.0)}
L_RANGE, M_RANGE = (2.0, 6.0), (0.0, 2.0)
JITTER = 0.30   # ölçek sınırlarına ±%30 oynama


def proxy_scores(mp: pd.DataFrame, start: int, end: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Her gösterge için 0-1 skor (yönlendirilmiş). W yönü '?' olduğundan ham bırakılır."""
    wide = mp.pivot_table(index="year", columns="proxy", values="value").reindex(range(start, end + 1))
    # Serinin sonundaki en fazla 2 eksik yıl son gözlemle taşınır (ör. BM oyları 2023'te bitiyor)
    wide = wide.apply(lambda c: c.where(c.index <= c.last_valid_index() + 2, np.nan).ffill(limit=2)
                      if c.last_valid_index() is not None else c)
    meta = mp.drop_duplicates("proxy").set_index("proxy")[["param", "direction"]]
    # Pencerede hiç değişmeyen gösterge bilgi taşımaz; ortalamaya girerse parametreyi sabite çeker
    const = [c for c in wide.columns if wide[c].dropna().nunique() <= 1]
    if const:
        print(f"Uyarı: değişkenliği olmayan göstergeler çıkarıldı: {', '.join(const)}")
        wide = wide.drop(columns=const)
    sc = wide.copy()
    for c in sc.columns:
        x = np.log1p(sc[c] / 100) if c in LOG_TRANSFORM else sc[c]
        lo, hi = x.min(), x.max()
        s = (x - lo) / (hi - lo) if hi > lo else x * 0
        sc[c] = 1 - s if meta.loc[c, "direction"] == "-" else s
    return sc, meta


B_FREEZE_FROM, B_BASE_YEARS = 2017, (2012, 2016)


def potential_b(sc: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """'Potansiyel B': B göstergelerini 2017'den itibaren 2012-2016 ortalamasında dondurur.
    Gözlenen B, F-35 dışlamasının kendisini (cezayı) ölçtüğü için içseldir; bu versiyon
    'ilişki onarılırsa geri gelecek fayda'yı temsil eder."""
    out = sc.copy()
    for c in [c for c in sc.columns if meta.loc[c, "param"] == "B"]:
        ref = sc.loc[B_BASE_YEARS[0]:B_BASE_YEARS[1], c].mean()
        out.loc[out.index >= B_FREEZE_FROM, c] = ref
    return out


def param_index(sc: pd.DataFrame, meta: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    out = {}
    for par in PARAMS:
        cols = [c for c in sc.columns if meta.loc[c, "param"] == par]
        if not cols:
            continue
        w = pd.Series({c: (weights or {}).get(c, 1.0) for c in cols})
        x = sc[cols]
        ww = x.notna().mul(w, axis=1)
        out[par] = (x.fillna(0).mul(w, axis=1).sum(axis=1) / ww.sum(axis=1)).where(ww.sum(axis=1) > 0)
    return pd.DataFrame(out)


def solve(K, B, P, p, L, W, m, kappa):
    kstar = P + (1 - p) * L - p * B
    credible = K > kstar
    consent = credible | (m > W)
    ask = consent & (p * B - (1 - p) * L > -K)
    return kstar, credible, ask


def monte_carlo(sc, meta, n=5000, seed=7):
    rng = np.random.default_rng(seed)
    years = sc.index.values
    cred = np.zeros(len(years)); askc = np.zeros(len(years)); margins = []
    proxies_by_par = {par: [c for c in sc.columns if meta.loc[c, "param"] == par] for par in PARAMS}
    for _ in range(n):
        wts = {}
        for par, cols in proxies_by_par.items():
            wts.update(dict(zip(cols, rng.dirichlet(np.ones(len(cols))) * len(cols))))
        idx = param_index(sc, meta, wts)
        if rng.random() < 0.5 and "W" in idx:      # W'nin yönü belirsiz: yarı yarıya ters çevir
            idx["W"] = 1 - idx["W"]
        val = {}
        for par, (lo, hi) in BASE_RANGE.items():
            a = lo + abs(lo if lo else 1) * rng.uniform(-JITTER, JITTER)
            b = hi + abs(hi) * rng.uniform(-JITTER, JITTER)
            if par == "p":
                a, b = np.clip([a, b], 0.05, 0.95)
            elif lo == 0:            # K ve κ: maliyet, tanım gereği negatif olamaz
                a = max(a, 0.0)
            a, b = min(a, b), max(a, b)
            s = idx[par] if par in idx else pd.Series(0.5, index=years)
            val[par] = (a + (b - a) * s.reindex(years)).values
        L = rng.uniform(*L_RANGE); m = rng.uniform(*M_RANGE)
        kstar, c, k = solve(val["K"], val["B"], val["P"], val["p"], L, val["W"], m, val["kappa"])
        ok = ~np.isnan(kstar) & ~np.isnan(val["K"])
        cred += np.where(ok, c, 0); askc += np.where(ok, k, 0)
        margins.append(val["K"] - kstar)
    M = np.array(margins)
    return pd.DataFrame({"year": years, "share_credible": cred / n, "share_ask_consent": askc / n,
                         "margin_p10": np.nanpercentile(M, 10, axis=0),
                         "margin_median": np.nanmedian(M, axis=0),
                         "margin_p90": np.nanpercentile(M, 90, axis=0)})


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=str(OUT / "model_params.csv"))
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--draws", type=int, default=5000)
    a = ap.parse_args()

    mp = pd.read_csv(a.params)
    missing = sorted(set(PARAMS) - set(mp["param"]))
    if missing:
        raise SystemExit(f"model_params.csv'de {missing} parametrelerinin hiç göstergesi yok. "
                         "collect_model_data.py'yi --skip panel olmadan yeniden çalıştırın.")
    sc0, meta = proxy_scores(mp, a.start, a.end)
    cals = []
    for version, sc in (("gozlenen_B", sc0), ("potansiyel_B", potential_b(sc0, meta))):
        cal = calibrate(sc, meta, a.draws)
        cal.insert(1, "version", version)
        cals.append(cal)
        if version == "gozlenen_B":
            param_index(sc, meta).round(4).to_csv(OUT / "param_index.csv")
            sc.round(4).to_csv(OUT / "proxy_scores.csv")
    cal = pd.concat(cals, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cal.round(4).to_csv(OUT / "calibration.csv", index=False)
    rep = ["Kalibrasyon özeti (K > K* ⇔ elden çıkarma tehdidi inandırıcı)"]
    for v, g in cal.groupby("version", sort=False):
        rep += ["", f"[{v}]", g[["year", "K_base", "B_base", "Kstar_base", "margin_base", "share_credible",
                                 "margin_p10", "margin_median", "margin_p90"]].round(2).to_string(index=False)]
    (OUT / "calibration_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


def calibrate(sc, meta, draws):
    idx = param_index(sc, meta)
    base = {par: BASE_RANGE[par][0] + (BASE_RANGE[par][1] - BASE_RANGE[par][0]) * idx[par]
            for par in BASE_RANGE if par in idx}
    L0, m0 = np.mean(L_RANGE), np.mean(M_RANGE)
    kstar, cred, ask = solve(base["K"], base["B"], base["P"], base["p"], L0, base["W"], m0, base["kappa"])
    cal = pd.DataFrame({"year": idx.index, **{f"{k}_base": v.values for k, v in base.items()},
                        "Kstar_base": kstar.values, "margin_base": (base["K"] - kstar).values})
    return cal.merge(monte_carlo(sc, meta, draws), on="year").dropna(subset=["Kstar_base"])


if __name__ == "__main__":
    main()
